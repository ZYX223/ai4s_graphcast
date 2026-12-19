"""MUSA file descriptor limit for the training launcher."""


def prepare_training():
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard) if hard >= 0 else 65536, hard))
