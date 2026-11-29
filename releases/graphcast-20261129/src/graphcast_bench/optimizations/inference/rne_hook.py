"""Round only the audited Linear input edges; never mutate shared tensors."""

import haiku as hk
import jax.numpy as jnp

from graphcast_bench.optimizations.inference.rounding import rne


class RneHook:
    """Haiku method interceptor for the Linear inputs selected by policy.json.

    ``targets`` maps each full Haiku module name to a policy row containing its
    frozen ``input_shape``.
    Installed by inference.runner.build_model, this object participates in JAX
    tracing. The compiled program executes RNE; Python does not run this callback
    for every later GPU launch. ``seen`` records unique traced module names.
    """

    def __init__(self, targets):
        self.targets = targets
        self.seen = set()

    def __call__(self, next_f, args, kwargs, context):
        """Replace one selected input, then return the intercepted method's result.

        Haiku supplies ``next_f`` (the next interceptor or bound method), the
        method's positional/keyword arguments, and ``context.module`` plus
        ``context.method_name``. For Linear.__call__, the first argument is the
        FP32 activation. Keep its shape, other arguments and parameters intact.
        The return value is the Linear output, not the rounded input tensor.
        """
        module = context.module
        if (
            not isinstance(module, hk.Linear)
            or context.method_name != "__call__"
            or module.module_name not in self.targets
        ):
            return next_f(*args, **kwargs)
        name = module.module_name
        value = args[0] if args else kwargs["inputs"]
        if list(value.shape) != self.targets[name]["input_shape"]:
            raise ValueError("Frozen Linear input shape changed: " + name)
        if value.dtype != jnp.float32:
            raise TypeError("Expected FP32 Linear input: " + name)
        self.seen.add(name)
        # Continue the same Haiku call with RNE(input). XLA can fuse this RNE
        # into the input producer; weight rounding belongs to the native router.
        if args:
            return next_f(rne(value), *args[1:], **kwargs)
        return next_f(**dict(kwargs, inputs=rne(value)))

    def verify_traced(self):
        """Require policy coverage during tracing; runtime GEMM counts are separate."""
        if self.seen != set(self.targets):
            raise ValueError(
                "RNE target layers not traced: " + str(sorted(set(self.targets) - self.seen))
            )
