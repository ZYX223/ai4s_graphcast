	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx938:xnack-"
	.globl	gencast_qk_flagtree             ; -- Begin function gencast_qk_flagtree
	.p2align	8
	.type	gencast_qk_flagtree,@function
gencast_qk_flagtree:                    ; @gencast_qk_flagtree
.Lfunc_begin0:
	.file	1 "/experiment/compile-a1" "qk-native-matrix.ttir"
	.loc	1 2 0                           ; qk-native-matrix.ttir:2:0
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x03, 0x30, 0x36, 0xe1 ; 
	.cfi_undefined 16
	.loc	1 23 10 prologue_end            ; qk-native-matrix.ttir:23:10
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	.loc	1 26 10                         ; qk-native-matrix.ttir:26:10
	s_mul_hi_i32 s0, s6, 0xcb8727c1
	s_add_i32 s0, s0, s6
	s_lshr_b32 s1, s0, 31
	s_ashr_i32 s2, s0, 8
	.loc	1 36 11                         ; qk-native-matrix.ttir:36:11
	s_mul_i32 s0, s7, 0x141080
	.loc	1 26 10                         ; qk-native-matrix.ttir:26:10
	s_add_i32 s2, s2, s1
	.loc	1 37 11                         ; qk-native-matrix.ttir:37:11
	s_ashr_i32 s1, s0, 31
	.loc	1 27 10                         ; qk-native-matrix.ttir:27:10
	s_lshl_b32 s33, s2, 5
	.loc	1 37 11                         ; qk-native-matrix.ttir:37:11
	s_lshl_b64 s[12:13], s[0:1], 2
	.loc	1 28 10                         ; qk-native-matrix.ttir:28:10
	v_lshrrev_b32_e32 v1, 7, v0
	.loc	1 37 11                         ; qk-native-matrix.ttir:37:11
	s_waitcnt lgkmcnt(0)
	s_add_u32 s3, s8, s12
	.loc	1 30 10                         ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v4, s33, v1
	.loc	1 37 11                         ; qk-native-matrix.ttir:37:11
	s_addc_u32 s8, s9, s13
	.loc	1 42 11                         ; qk-native-matrix.ttir:42:11
	v_and_b32_e32 v1, 0x7f, v0
	s_movk_i32 s9, 0x2821
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_mov_b32_e32 v2, 0
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v4
	v_lshlrev_b32_e32 v5, 2, v1
	v_mov_b32_e32 v3, 0
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_2
; %bb.1:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	v_lshlrev_b32_e32 v6, 7, v4
	v_ashrrev_i32_e32 v7, 31, v6
	v_lshlrev_b64 v[6:7], 2, v[6:7]
	v_mov_b32_e32 v3, s8
	v_add_co_u32_e32 v6, vcc, s3, v6
	v_addc_co_u32_e32 v3, vcc, v3, v7, vcc
	v_add_co_u32_e32 v6, vcc, v6, v5
	v_addc_co_u32_e32 v7, vcc, 0, v3, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v3, v[6:7], off
.LBB0_2:
	.loc	1 0 11                          ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v6, 2, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v6
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_4
; %bb.3:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v6, 7, v6
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v7, 31, v6
	v_lshlrev_b64 v[6:7], 2, v[6:7]
	v_mov_b32_e32 v2, s8
	v_add_co_u32_e32 v6, vcc, s3, v6
	v_addc_co_u32_e32 v2, vcc, v2, v7, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_add_co_u32_e32 v5, vcc, v6, v5
	v_addc_co_u32_e32 v6, vcc, 0, v2, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v2, v[5:6], off
.LBB0_4:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v7, 4, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v7
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v6, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_6
; %bb.5:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v6, 7, v7
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v7, 31, v6
	v_lshlrev_b64 v[6:7], 2, v[6:7]
	v_mov_b32_e32 v8, s8
	v_add_co_u32_e32 v6, vcc, s3, v6
	v_addc_co_u32_e32 v7, vcc, v8, v7, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v8, 2, v1
	v_add_co_u32_e32 v6, vcc, v6, v8
	v_addc_co_u32_e32 v7, vcc, 0, v7, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v6, v[6:7], off
.LBB0_6:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v7, 6, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v7
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_8
; %bb.7:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v7, 7, v7
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v8, 31, v7
	v_lshlrev_b64 v[7:8], 2, v[7:8]
	v_mov_b32_e32 v5, s8
	v_add_co_u32_e32 v7, vcc, s3, v7
	v_addc_co_u32_e32 v5, vcc, v5, v8, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v8, 2, v1
	v_add_co_u32_e32 v7, vcc, v7, v8
	v_addc_co_u32_e32 v8, vcc, 0, v5, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v5, v[7:8], off
.LBB0_8:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v9, 8, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v9
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v8, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_10
; %bb.9:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v8, 7, v9
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v9, 31, v8
	v_lshlrev_b64 v[8:9], 2, v[8:9]
	v_mov_b32_e32 v10, s8
	v_add_co_u32_e32 v8, vcc, s3, v8
	v_addc_co_u32_e32 v9, vcc, v10, v9, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v10, 2, v1
	v_add_co_u32_e32 v8, vcc, v8, v10
	v_addc_co_u32_e32 v9, vcc, 0, v9, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v8, v[8:9], off
.LBB0_10:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v9, 10, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v9
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_12
; %bb.11:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v9, 7, v9
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v10, 31, v9
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_mov_b32_e32 v7, s8
	v_add_co_u32_e32 v9, vcc, s3, v9
	v_addc_co_u32_e32 v7, vcc, v7, v10, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v10, 2, v1
	v_add_co_u32_e32 v9, vcc, v9, v10
	v_addc_co_u32_e32 v10, vcc, 0, v7, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v7, v[9:10], off
.LBB0_12:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v11, 12, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v11
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v9, 0
	v_mov_b32_e32 v10, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_14
; %bb.13:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v10, 7, v11
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v11, 31, v10
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_mov_b32_e32 v12, s8
	v_add_co_u32_e32 v10, vcc, s3, v10
	v_addc_co_u32_e32 v11, vcc, v12, v11, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v12, 2, v1
	v_add_co_u32_e32 v10, vcc, v10, v12
	v_addc_co_u32_e32 v11, vcc, 0, v11, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v10, v[10:11], off
.LBB0_14:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v11, 14, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v11
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_16
; %bb.15:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v11, 7, v11
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v12, 31, v11
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_mov_b32_e32 v9, s8
	v_add_co_u32_e32 v11, vcc, s3, v11
	v_addc_co_u32_e32 v9, vcc, v9, v12, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v12, 2, v1
	v_add_co_u32_e32 v11, vcc, v11, v12
	v_addc_co_u32_e32 v12, vcc, 0, v9, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v9, v[11:12], off
.LBB0_16:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v13, 16, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v13
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v11, 0
	v_mov_b32_e32 v12, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_18
; %bb.17:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v12, 7, v13
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v13, 31, v12
	v_lshlrev_b64 v[12:13], 2, v[12:13]
	v_mov_b32_e32 v14, s8
	v_add_co_u32_e32 v12, vcc, s3, v12
	v_addc_co_u32_e32 v13, vcc, v14, v13, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v14, 2, v1
	v_add_co_u32_e32 v12, vcc, v12, v14
	v_addc_co_u32_e32 v13, vcc, 0, v13, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v12, v[12:13], off
.LBB0_18:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v13, 18, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v13
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_20
; %bb.19:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v13, 7, v13
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v14, 31, v13
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_mov_b32_e32 v11, s8
	v_add_co_u32_e32 v13, vcc, s3, v13
	v_addc_co_u32_e32 v11, vcc, v11, v14, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v14, 2, v1
	v_add_co_u32_e32 v13, vcc, v13, v14
	v_addc_co_u32_e32 v14, vcc, 0, v11, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v11, v[13:14], off
.LBB0_20:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v15, 20, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v15
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_22
; %bb.21:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v14, 7, v15
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v15, 31, v14
	v_lshlrev_b64 v[14:15], 2, v[14:15]
	v_mov_b32_e32 v16, s8
	v_add_co_u32_e32 v14, vcc, s3, v14
	v_addc_co_u32_e32 v15, vcc, v16, v15, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v16, 2, v1
	v_add_co_u32_e32 v14, vcc, v14, v16
	v_addc_co_u32_e32 v15, vcc, 0, v15, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v14, v[14:15], off
.LBB0_22:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v15, 22, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v15
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_24
; %bb.23:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v15, 7, v15
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v16, 31, v15
	v_lshlrev_b64 v[15:16], 2, v[15:16]
	v_mov_b32_e32 v13, s8
	v_add_co_u32_e32 v15, vcc, s3, v15
	v_addc_co_u32_e32 v13, vcc, v13, v16, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v16, 2, v1
	v_add_co_u32_e32 v15, vcc, v15, v16
	v_addc_co_u32_e32 v16, vcc, 0, v13, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v13, v[15:16], off
.LBB0_24:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v17, 24, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v17
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_26
; %bb.25:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v16, 7, v17
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v17, 31, v16
	v_lshlrev_b64 v[16:17], 2, v[16:17]
	v_mov_b32_e32 v18, s8
	v_add_co_u32_e32 v16, vcc, s3, v16
	v_addc_co_u32_e32 v17, vcc, v18, v17, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v18, 2, v1
	v_add_co_u32_e32 v16, vcc, v16, v18
	v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v16, v[16:17], off
.LBB0_26:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v17, 26, v4
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s9, v17
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_28
; %bb.27:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v17, 7, v17
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v18, 31, v17
	v_lshlrev_b64 v[17:18], 2, v[17:18]
	v_mov_b32_e32 v15, s8
	v_add_co_u32_e32 v17, vcc, s3, v17
	v_addc_co_u32_e32 v15, vcc, v15, v18, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v18, 2, v1
	v_add_co_u32_e32 v17, vcc, v17, v18
	v_addc_co_u32_e32 v18, vcc, 0, v15, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v15, v[17:18], off
.LBB0_28:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	s_load_dwordx2 s[54:55], s[4:5], 0x10
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v18, 28, v4
	s_movk_i32 s4, 0x2821
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s4, v18
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v19, 0
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_30
; %bb.29:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v18, 7, v18
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v19, 31, v18
	v_lshlrev_b64 v[18:19], 2, v[18:19]
	v_mov_b32_e32 v20, s8
	v_add_co_u32_e32 v18, vcc, s3, v18
	v_addc_co_u32_e32 v19, vcc, v20, v19, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v20, 2, v1
	v_add_co_u32_e32 v18, vcc, v18, v20
	v_addc_co_u32_e32 v19, vcc, 0, v19, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v19, v[18:19], off
.LBB0_30:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v4, 30, v4
	v_and_b32_e32 v18, 0x80, v0
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s4, v4
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_32
; %bb.31:
	.loc	1 39 11                         ; qk-native-matrix.ttir:39:11
	v_lshlrev_b32_e32 v20, 7, v4
	.loc	1 41 11                         ; qk-native-matrix.ttir:41:11
	v_ashrrev_i32_e32 v21, 31, v20
	v_lshlrev_b64 v[20:21], 2, v[20:21]
	v_mov_b32_e32 v4, s8
	v_add_co_u32_e32 v17, vcc, s3, v20
	v_addc_co_u32_e32 v4, vcc, v4, v21, vcc
	.loc	1 45 11                         ; qk-native-matrix.ttir:45:11
	v_lshlrev_b32_e32 v20, 2, v1
	v_add_co_u32_e32 v20, vcc, v17, v20
	v_addc_co_u32_e32 v21, vcc, 0, v4, vcc
	.loc	1 48 11                         ; qk-native-matrix.ttir:48:11
	global_load_dword v17, v[20:21], off
.LBB0_32:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[0:1]
	.loc	1 70 11 is_stmt 1               ; qk-native-matrix.ttir:70:11
	v_mov_b32_e32 v4, 0x208
	.loc	1 28 10                         ; qk-native-matrix.ttir:28:10
	v_cmp_eq_u32_e64 s[0:1], 0, v18
	.loc	1 70 11                         ; qk-native-matrix.ttir:70:11
	v_lshlrev_b32_e32 v1, 2, v1
	v_cndmask_b32_e64 v4, v4, 0, s[0:1]
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v4, 0, v1
	s_waitcnt vmcnt(0)
	ds_write2st64_b32 v4, v3, v12 offset1:32
	v_xor_b32_e32 v3, 0x410, v1
	v_add_u32_e32 v3, 0, v3
	.loc	1 31 10                         ; qk-native-matrix.ttir:31:10
	s_mulk_i32 s2, 0xfebe
	.loc	1 70 11                         ; qk-native-matrix.ttir:70:11
	ds_write2st64_b32 v3, v2, v11 offset1:32
	.loc	1 28 10                         ; qk-native-matrix.ttir:28:10
	v_and_b32_e32 v2, 31, v0
	.loc	1 31 10                         ; qk-native-matrix.ttir:31:10
	s_add_i32 s2, s2, s6
	.loc	1 34 11                         ; qk-native-matrix.ttir:34:11
	v_lshl_or_b32 v37, s2, 5, v2
	.loc	1 70 11                         ; qk-native-matrix.ttir:70:11
	v_xor_b32_e32 v2, 0x820, v1
	v_add_u32_e32 v2, 0, v2
	ds_write2st64_b32 v2, v6, v14 offset1:32
	v_xor_b32_e32 v2, 0xc30, v1
	v_add_u32_e32 v2, 0, v2
	ds_write2st64_b32 v2, v5, v13 offset1:32
	v_xor_b32_e32 v2, 0x1040, v1
	v_add_u32_e32 v2, 0, v2
	ds_write2st64_b32 v2, v8, v16 offset1:32
	v_xor_b32_e32 v2, 0x1450, v1
	v_add_u32_e32 v2, 0, v2
	ds_write2st64_b32 v2, v7, v15 offset1:32
	v_xor_b32_e32 v2, 0x1860, v1
	v_add_u32_e32 v2, 0, v2
	ds_write2st64_b32 v2, v10, v19 offset1:32
	v_xor_b32_e32 v1, 0x1c70, v1
	v_and_b32_e32 v2, 15, v0
	v_and_b32_e32 v3, 48, v0
	v_add_u32_e32 v1, 0, v1
	v_lshlrev_b32_e32 v4, 3, v2
	v_lshrrev_b32_e32 v5, 1, v3
	ds_write2st64_b32 v1, v9, v17 offset1:32
	v_lshlrev_b32_e32 v1, 9, v2
	v_lshlrev_b32_e32 v6, 6, v18
	v_xor_b32_e32 v4, v4, v5
	v_or3_b32 v1, v1, v6, v4
	v_add_u32_e32 v5, 0, v1
	v_xad_u32 v6, v1, 32, 0
	v_xad_u32 v7, v1, 64, 0
	v_xor_b32_e32 v1, 0x60, v1
	s_waitcnt lgkmcnt(0)
	s_barrier
	v_add_u32_e32 v1, 0, v1
	ds_read2_b64 v[33:36], v5 offset1:16
	ds_read2_b64 v[17:20], v5 offset0:32 offset1:48
	ds_read2_b64 v[29:32], v6 offset1:16
	ds_read2_b64 v[13:16], v6 offset0:32 offset1:48
	ds_read2_b64 v[25:28], v7 offset1:16
	ds_read2_b64 v[9:12], v7 offset0:32 offset1:48
	ds_read2_b64 v[21:24], v1 offset1:16
	ds_read2_b64 v[5:8], v1 offset0:32 offset1:48
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_ashrrev_i32_e32 v38, 31, v37
	.loc	1 28 10                         ; qk-native-matrix.ttir:28:10
	v_lshrrev_b32_e32 v42, 5, v0
	s_movk_i32 s6, 0x2821
	v_lshlrev_b64 v[39:40], 2, v[37:38]
	v_or_b32_e32 v41, 24, v42
	.loc	1 58 11                         ; qk-native-matrix.ttir:58:11
	v_cmp_gt_i32_e64 s[2:3], s6, v37
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v1, 0
	.loc	1 60 11                         ; qk-native-matrix.ttir:60:11
	s_and_saveexec_b64 s[4:5], s[2:3]
	s_cbranch_execz .LBB0_34
; %bb.33:
	.loc	1 49 11                         ; qk-native-matrix.ttir:49:11
	s_add_u32 s8, s10, s12
	.loc	1 51 11                         ; qk-native-matrix.ttir:51:11
	v_mul_u32_u24_e32 v4, 0x2821, v42
	.loc	1 49 11                         ; qk-native-matrix.ttir:49:11
	s_addc_u32 s9, s11, s13
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_lshlrev_b32_e32 v4, 2, v4
	v_add_co_u32_e32 v45, vcc, s8, v4
	v_mov_b32_e32 v43, s9
	v_addc_co_u32_e32 v48, vcc, 0, v43, vcc
	.loc	1 50 11                         ; qk-native-matrix.ttir:50:11
	v_or_b32_e32 v43, 0x78, v42
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_mul_u32_u24_e32 v43, 0xa084, v43
	v_add_co_u32_e32 v43, vcc, s8, v43
	v_mov_b32_e32 v44, s9
	v_addc_co_u32_e32 v44, vcc, 0, v44, vcc
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_add_co_u32_e32 v58, vcc, v43, v39
	.loc	1 50 11                         ; qk-native-matrix.ttir:50:11
	v_or_b32_e32 v43, 0x58, v42
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_addc_co_u32_e32 v59, vcc, v44, v40, vcc
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_mul_u32_u24_e32 v43, 0xa084, v43
	v_add_co_u32_e32 v43, vcc, s8, v43
	v_mov_b32_e32 v44, s9
	v_addc_co_u32_e32 v44, vcc, 0, v44, vcc
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_add_co_u32_e32 v54, vcc, v43, v39
	.loc	1 50 11                         ; qk-native-matrix.ttir:50:11
	v_or_b32_e32 v43, 56, v42
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_addc_co_u32_e32 v55, vcc, v44, v40, vcc
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_mul_u32_u24_e32 v43, 0xa084, v43
	v_add_co_u32_e32 v43, vcc, s8, v43
	v_mov_b32_e32 v44, s9
	v_addc_co_u32_e32 v44, vcc, 0, v44, vcc
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_add_co_u32_e32 v50, vcc, v43, v39
	v_addc_co_u32_e32 v51, vcc, v44, v40, vcc
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_mul_u32_u24_e32 v43, 0xa084, v41
	v_add_co_u32_e32 v43, vcc, s8, v43
	v_mov_b32_e32 v44, s9
	v_addc_co_u32_e32 v44, vcc, 0, v44, vcc
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_add_co_u32_e32 v46, vcc, v43, v39
	v_addc_co_u32_e32 v47, vcc, v44, v40, vcc
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_add_u32_e32 v4, 0x50420, v4
	v_add_co_u32_e32 v4, vcc, s8, v4
	v_mov_b32_e32 v43, s9
	v_addc_co_u32_e32 v44, vcc, 0, v43, vcc
	.loc	1 57 11                         ; qk-native-matrix.ttir:57:11
	v_add_co_u32_e32 v43, vcc, v4, v39
	v_addc_co_u32_e32 v44, vcc, v44, v40, vcc
	.loc	1 53 11                         ; qk-native-matrix.ttir:53:11
	v_add_co_u32_e32 v60, vcc, v45, v39
	v_addc_co_u32_e32 v61, vcc, v48, v40, vcc
	.loc	1 60 11                         ; qk-native-matrix.ttir:60:11
	s_mov_b32 s8, 0xa0000
	v_add_co_u32_e32 v48, vcc, s8, v60
	v_addc_co_u32_e32 v49, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x141000
	global_load_dword v4, v[60:61], off
	global_load_dword v44, v[43:44], off
	global_load_dword v45, v[48:49], off offset:2112
	global_load_dword v46, v[46:47], off
	v_add_co_u32_e32 v47, vcc, s8, v60
	v_addc_co_u32_e32 v48, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x191000
	global_load_dword v47, v[47:48], off offset:128
	v_add_co_u32_e32 v48, vcc, s8, v60
	v_addc_co_u32_e32 v49, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x1e1000
	v_add_co_u32_e32 v52, vcc, s8, v60
	v_addc_co_u32_e32 v53, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x282000
	global_load_dword v48, v[48:49], off offset:1184
	global_load_dword v49, v[52:53], off offset:2240
	global_load_dword v50, v[50:51], off
	v_add_co_u32_e32 v51, vcc, s8, v60
	v_addc_co_u32_e32 v52, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x2d2000
	global_load_dword v51, v[51:52], off offset:256
	v_add_co_u32_e32 v52, vcc, s8, v60
	v_addc_co_u32_e32 v53, vcc, 0, v61, vcc
	s_mov_b32 s8, 0x322000
	v_add_co_u32_e32 v56, vcc, s8, v60
	v_addc_co_u32_e32 v57, vcc, 0, v61, vcc
	global_load_dword v52, v[52:53], off offset:1312
	global_load_dword v53, v[56:57], off offset:2368
	global_load_dword v54, v[54:55], off
	v_add_co_u32_e32 v55, vcc, 0x3c3000, v60
	v_addc_co_u32_e32 v56, vcc, 0, v61, vcc
	global_load_dword v55, v[55:56], off offset:384
	v_add_co_u32_e32 v56, vcc, 0x413000, v60
	v_addc_co_u32_e32 v57, vcc, 0, v61, vcc
	v_add_co_u32_e32 v60, vcc, 0x463000, v60
	v_addc_co_u32_e32 v61, vcc, 0, v61, vcc
	global_load_dword v56, v[56:57], off offset:1440
	global_load_dword v57, v[60:61], off offset:2496
	global_load_dword v58, v[58:59], off
.LBB0_34:
	.loc	1 0 11 is_stmt 0                ; qk-native-matrix.ttir:0:11
	s_or_b64 exec, exec, s[4:5]
	.loc	1 80 11 is_stmt 1               ; qk-native-matrix.ttir:80:11
	v_lshlrev_b32_e32 v43, 2, v0
	v_add_u32_e32 v59, 0, v43
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	ds_write2st64_b32 v59, v4, v44 offset1:4
	ds_write2st64_b32 v59, v45, v46 offset0:8 offset1:12
	ds_write2st64_b32 v59, v47, v48 offset0:16 offset1:20
	ds_write2st64_b32 v59, v49, v50 offset0:24 offset1:28
	ds_write2st64_b32 v59, v51, v52 offset0:32 offset1:36
	ds_write2st64_b32 v59, v53, v54 offset0:40 offset1:44
	ds_write2st64_b32 v59, v55, v56 offset0:48 offset1:52
	ds_write2st64_b32 v59, v57, v58 offset0:56 offset1:60
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v46, v33, 13, 1
	v_bfe_u32 v47, v34, 13, 1
	s_movk_i32 s56, 0xfff
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_and_b32_e32 v44, 64, v0
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v47, v34, v47, s56
	v_add3_u32 v46, v33, v46, s56
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_lshlrev_b32_e32 v3, 4, v3
	v_lshlrev_b32_e32 v2, 2, v2
	v_add_u32_e32 v4, 0, v44
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[10:11], v33, v33
	v_cmp_u_f32_e64 s[12:13], v34, v34
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v46, 0xffffe000, v46
	v_and_b32_e32 v47, 0xffffe000, v47
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v33, 0x400000, v33
	v_or_b32_e32 v34, 0x400000, v34
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add3_u32 v45, v4, v3, v2
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v34, v47, v34, s[12:13]
	v_cndmask_b32_e64 v33, v46, v33, s[10:11]
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v46, v29, 13, 1
	v_bfe_u32 v47, v30, 13, 1
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read2_b32 v[2:3], v45 offset1:32
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v47, v30, v47, s56
	v_add3_u32 v46, v29, v46, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[14:15], v29, v29
	v_cmp_u_f32_e64 s[8:9], v30, v30
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v46, 0xffffe000, v46
	v_and_b32_e32 v47, 0xffffe000, v47
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v29, 0x400000, v29
	v_or_b32_e32 v30, 0x400000, v30
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v30, v47, v30, s[8:9]
	v_cndmask_b32_e64 v29, v46, v29, s[14:15]
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v46, v25, 13, 1
	v_bfe_u32 v47, v26, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v47, v26, v47, s56
	v_add3_u32 v46, v25, v46, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e32 vcc, v25, v25
	v_cmp_u_f32_e64 s[4:5], v26, v26
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v46, 0xffffe000, v46
	v_and_b32_e32 v47, 0xffffe000, v47
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v25, 0x400000, v25
	v_or_b32_e32 v26, 0x400000, v26
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v26, v47, v26, s[4:5]
	v_cndmask_b32_e32 v25, v46, v25, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v46, v2, 13, 1
	v_bfe_u32 v47, v3, 13, 1
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v4, 0x400, v45
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v48, v3, v47, s56
	v_add3_u32 v49, v2, v46, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v2, v2
	v_cmp_u_f32_e64 s[4:5], v3, v3
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v2, 0x400000, v2
	v_or_b32_e32 v3, 0x400000, v3
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[46:47], v4 offset1:32
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v4, 0xffffe000, v49
	v_and_b32_e32 v48, 0xffffe000, v48
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v49, v48, v3, s[4:5]
	v_cndmask_b32_e32 v48, v4, v2, vcc
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v2, 0x800, v45
	ds_read2_b32 v[50:51], v2 offset1:32
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mov_b32_e32 v2, v1
	v_mov_b32_e32 v3, v1
	v_mov_b32_e32 v4, v1
	s_nop 1
	v_mmac_f32_16x16x8_tf32 v[1:4], v[33:34], v[48:49], v[1:4] lit
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v33, v21, 13, 1
	v_bfe_u32 v34, v35, 13, 1
	v_bfe_u32 v48, v36, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v33, v21, v33, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[10:11], v21, v21
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v48, v36, v48, s56
	v_add3_u32 v34, v35, v34, s56
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v33, 0xffffe000, v33
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v21, 0x400000, v21
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e32 vcc, v35, v35
	v_cmp_u_f32_e64 s[4:5], v36, v36
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v35, 0x400000, v35
	v_or_b32_e32 v36, 0x400000, v36
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v21, v33, v21, s[10:11]
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v33, 0xffffe000, v34
	v_and_b32_e32 v34, 0xffffe000, v48
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v34, v34, v36, s[4:5]
	v_cndmask_b32_e32 v33, v33, v35, vcc
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v35, v31, 13, 1
	v_bfe_u32 v36, v32, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[46:47], v31, v31
	v_cmp_u_f32_e64 s[48:49], v32, v32
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v36, v32, v36, s56
	v_add3_u32 v35, v31, v35, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v48, 0x400000, v31
	v_or_b32_e32 v52, 0x400000, v32
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v31, v27, 13, 1
	v_bfe_u32 v32, v28, 13, 1
	v_bfe_u32 v49, v22, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[36:37], v27, v27
	v_cmp_u_f32_e64 s[38:39], v28, v28
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v53, v28, v32, s56
	v_add3_u32 v54, v27, v31, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v55, 0x400000, v27
	v_or_b32_e32 v56, 0x400000, v28
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v27, v23, 13, 1
	v_bfe_u32 v28, v24, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v49, v22, v49, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[18:19], v23, v23
	v_cmp_u_f32_e64 s[20:21], v24, v24
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v57, v24, v28, s56
	v_add3_u32 v58, v23, v27, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v59, 0x400000, v23
	v_or_b32_e32 v60, 0x400000, v24
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v23, v46, 13, 1
	v_bfe_u32 v24, v47, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[8:9], v22, v22
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v49, 0xffffe000, v49
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v22, 0x400000, v22
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v27, v47, v24, s56
	v_add3_u32 v28, v46, v23, s56
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v22, v49, v22, s[8:9]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v49, 0xc00, v45
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v46, v46
	v_cmp_u_f32_e64 s[4:5], v47, v47
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v31, 0x400000, v46
	v_or_b32_e32 v32, 0x400000, v47
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v46, 0xffffe000, v28
	v_and_b32_e32 v27, 0xffffe000, v27
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[23:24], v49 offset1:32
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v28, v27, v32, s[4:5]
	v_cndmask_b32_e32 v27, v46, v31, vcc
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	s_nop 1
	v_mmac_f32_16x16x8_tf32 v[1:4], v[29:30], v[27:28], v[1:4] lit
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v28, v50, 13, 1
	v_bfe_u32 v29, v51, 13, 1
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v27, v17, 13, 1
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v29, v51, v29, s56
	v_add3_u32 v28, v50, v28, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e64 s[50:51], v50, v50
	v_cmp_u_f32_e64 s[52:53], v51, v51
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v30, 0x400000, v50
	v_or_b32_e32 v46, 0x400000, v51
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v49, v17, v27, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v27, 0xffffe000, v28
	v_and_b32_e32 v28, 0xffffe000, v29
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v31, 0x1000, v45
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v47, v18, 13, 1
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v28, v28, v46, s[52:53]
	v_cndmask_b32_e64 v27, v27, v30, s[50:51]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[31:32], v31 offset1:32
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[42:43], v18, v18
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v47, v18, v47, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v30, 0x400000, v18
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[25:26], v[27:28], v[1:4] lit
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v18, v23, 13, 1
	v_bfe_u32 v25, v24, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[40:41], v17, v17
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v29, 0x400000, v17
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v17, v13, 13, 1
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v25, v24, v25, s56
	v_add3_u32 v18, v23, v18, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e64 s[50:51], v23, v23
	v_cmp_u_f32_e64 s[52:53], v24, v24
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v23, 0x400000, v23
	v_or_b32_e32 v24, 0x400000, v24
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v27, v13, v17, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v17, 0xffffe000, v18
	v_and_b32_e32 v18, 0xffffe000, v25
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v18, v18, v24, s[52:53]
	v_cndmask_b32_e64 v17, v17, v23, s[50:51]
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v26, v14, 13, 1
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	s_nop 0
	v_mmac_f32_16x16x8_tf32 v[1:4], v[21:22], v[17:18], v[1:4] lit
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v22, v10, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[34:35], v14, v14
	v_cmp_u_f32_e64 s[28:29], v10, v10
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v26, v14, v26, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v23, 0x400000, v14
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v14, v31, 13, 1
	v_bfe_u32 v17, v32, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v28, v10, v22, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v46, 0x400000, v10
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v10, v19, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[30:31], v13, v13
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v24, 0x400000, v13
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v13, v9, 13, 1
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v17, v32, v17, s56
	v_add3_u32 v14, v31, v14, s56
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v50, v19, v10, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v10, v15, 13, 1
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e64 s[50:51], v31, v31
	v_cmp_u_f32_e64 s[52:53], v32, v32
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v18, 0x400000, v31
	v_or_b32_e32 v21, 0x400000, v32
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v31, v9, v13, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v13, 0xffffe000, v14
	v_and_b32_e32 v14, 0xffffe000, v17
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v63, v15, v10, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v10, v11, 13, 1
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v14, v14, v21, s[52:53]
	v_cndmask_b32_e64 v13, v13, v18, s[50:51]
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v67, v11, v10, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v10, v6, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[26:27], v9, v9
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v32, 0x400000, v9
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[33:34], v[13:14], v[1:4] lit
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v9, v5, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v33, v6, v10, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v10, v8, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[4:5], v8, v8
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v13, v20, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v70, v5, v9, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v9, v7, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v71, v8, v10, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v75, 0x400000, v8
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v8, 0x1400, v45
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v34, v20, v13, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v13, v16, 13, 1
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v72, v7, v9, s56
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[8:9], v8 offset1:32
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v62, v16, v13, s56
	.loc	1 63 11                         ; qk-native-matrix.ttir:63:11
	v_bfe_u32 v13, v12, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[12:13], v16, v16
	v_cmp_u_f32_e64 s[8:9], v12, v12
	v_cmp_u_f32_e32 vcc, v7, v7
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v65, 0x400000, v16
	.loc	1 65 11                         ; qk-native-matrix.ttir:65:11
	v_add3_u32 v66, v12, v13, s56
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v69, 0x400000, v12
	v_or_b32_e32 v74, 0x400000, v7
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v7, 0xffffe000, v36
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v12, 0x1800, v45
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v36, 0xffffe000, v62
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[12:13], v12 offset1:32
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v18, 0xffffe000, v49
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v49, v36, v65, s[12:13]
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v36, 0xffffe000, v66
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[44:45], v11, v11
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v68, 0x400000, v11
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v10, 0xffffe000, v54
	v_and_b32_e32 v11, 0xffffe000, v53
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v53, v36, v69, s[8:9]
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v36, 0xffffe000, v72
	v_and_b32_e32 v54, 0xffffe000, v71
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v11, v11, v56, s[38:39]
	v_cndmask_b32_e64 v10, v10, v55, s[36:37]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v16, 0x1c00, v45
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v55, v54, v75, s[4:5]
	v_cndmask_b32_e32 v54, v36, v74, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v8, 13, 1
	v_bfe_u32 v56, v9, 13, 1
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[16:17], v16 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v9, v56, s56
	v_add3_u32 v36, v8, v36, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v8, v8
	v_cmp_u_f32_e64 s[4:5], v9, v9
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v8, 0x400000, v8
	v_or_b32_e32 v9, 0x400000, v9
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[16:17], v20, v20
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v61, 0x400000, v20
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v20, 0x2000, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v9, v56, v9, s[4:5]
	v_cndmask_b32_e32 v8, v36, v8, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v12, 13, 1
	v_bfe_u32 v56, v13, 13, 1
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[20:21], v20 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v13, v56, s56
	v_add3_u32 v36, v12, v36, s56
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v22, 0xffffe000, v27
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v12, v12
	v_cmp_u_f32_e64 s[4:5], v13, v13
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v12, 0x400000, v12
	v_or_b32_e32 v13, 0x400000, v13
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v25, 0xffffe000, v26
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v22, v22, v24, s[30:31]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v24, 0x2400, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v13, v56, v13, s[4:5]
	v_cndmask_b32_e32 v12, v36, v12, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v16, 13, 1
	v_bfe_u32 v56, v17, 13, 1
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v23, v25, v23, s[34:35]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[24:25], v24 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v17, v56, s56
	v_add3_u32 v36, v16, v36, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v16, v16
	v_cmp_u_f32_e64 s[4:5], v17, v17
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v16, 0x400000, v16
	v_or_b32_e32 v17, 0x400000, v17
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v27, 0xffffe000, v28
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v28, 0x2800, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v17, v56, v17, s[4:5]
	v_cndmask_b32_e32 v16, v36, v16, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v20, 13, 1
	v_bfe_u32 v56, v21, 13, 1
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[14:15], v19, v19
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v51, 0x400000, v19
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v19, 0xffffe000, v47
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v18, v18, v29, s[40:41]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[28:29], v28 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v21, v56, s56
	v_add3_u32 v36, v20, v36, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[22:23], v5, v5
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v5, 0x400000, v5
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v19, v19, v30, s[42:43]
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v30, 0xffffe000, v70
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v20, v20
	v_cmp_u_f32_e64 s[4:5], v21, v21
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v20, 0x400000, v20
	v_or_b32_e32 v21, 0x400000, v21
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v26, 0xffffe000, v31
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v30, v30, v5, s[22:23]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v5, 0x2c00, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v21, v56, v21, s[4:5]
	v_cndmask_b32_e32 v20, v36, v20, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v24, 13, 1
	v_bfe_u32 v56, v25, 13, 1
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v26, v26, v32, s[26:27]
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v31, 0xffffe000, v33
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[32:33], v5 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v25, v56, s56
	v_add3_u32 v36, v24, v36, s56
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v5, 0xffffe000, v50
	v_and_b32_e32 v34, 0xffffe000, v34
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v24, v24
	v_cmp_u_f32_e64 s[4:5], v25, v25
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v24, 0x400000, v24
	v_or_b32_e32 v25, 0x400000, v25
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[24:25], v6, v6
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v73, 0x400000, v6
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v6, 0xffffe000, v35
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v35, v34, v61, s[16:17]
	v_cndmask_b32_e64 v34, v5, v51, s[14:15]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v5, 0x3000, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v25, v56, v25, s[4:5]
	v_cndmask_b32_e32 v24, v36, v24, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v28, 13, 1
	v_bfe_u32 v56, v29, 13, 1
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v27, v27, v46, s[28:29]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[46:47], v5 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v29, v56, s56
	v_add3_u32 v36, v28, v36, s56
	.loc	1 67 11                         ; qk-native-matrix.ttir:67:11
	v_cmp_u_f32_e64 s[10:11], v15, v15
	.loc	1 68 11                         ; qk-native-matrix.ttir:68:11
	v_or_b32_e32 v64, 0x400000, v15
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v5, 0xffffe000, v63
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v28, v28
	v_cmp_u_f32_e64 s[4:5], v29, v29
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v28, 0x400000, v28
	v_or_b32_e32 v29, 0x400000, v29
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v6, v6, v48, s[46:47]
	v_cndmask_b32_e64 v48, v5, v64, s[10:11]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v5, 0x3400, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v29, v56, v29, s[4:5]
	v_cndmask_b32_e32 v28, v36, v28, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v32, 13, 1
	v_bfe_u32 v56, v33, 13, 1
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[50:51], v5 offset1:32
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v33, v56, s56
	v_add3_u32 v36, v32, v36, s56
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v32, v32
	v_cmp_u_f32_e64 s[4:5], v33, v33
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v32, 0x400000, v32
	v_or_b32_e32 v33, 0x400000, v33
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v33, v56, v33, s[4:5]
	v_cndmask_b32_e32 v32, v36, v32, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v36, v46, 13, 1
	v_bfe_u32 v56, v47, 13, 1
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v47, v56, s56
	v_add3_u32 v36, v46, v36, s56
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v5, 0xffffe000, v67
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	v_and_b32_e32 v56, 0xffffe000, v56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v46, v46
	v_cmp_u_f32_e64 s[4:5], v47, v47
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v46, 0x400000, v46
	v_or_b32_e32 v47, 0x400000, v47
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v7, v7, v52, s[48:49]
	v_cndmask_b32_e64 v52, v5, v68, s[44:45]
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v5, 0x3800, v45
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v47, v56, v47, s[4:5]
	v_cndmask_b32_e32 v46, v36, v46, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v36, v50, 13, 1
	v_bfe_u32 v56, v51, 13, 1
	.loc	1 66 11                         ; qk-native-matrix.ttir:66:11
	v_and_b32_e32 v14, 0xffffe000, v58
	v_and_b32_e32 v15, 0xffffe000, v57
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v56, v51, v56, s56
	v_add3_u32 v36, v50, v36, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v50, v50
	v_cmp_u_f32_e64 s[4:5], v51, v51
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v58, 0x400000, v50
	v_or_b32_e32 v57, 0x400000, v51
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[50:51], v5 offset1:32
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v5, 0xffffe000, v36
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	v_add_u32_e32 v45, 0x3c00, v45
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v14, v14, v59, s[18:19]
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v56
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e32 v56, v5, v58, vcc
	.loc	1 80 11                         ; qk-native-matrix.ttir:80:11
	ds_read2_b32 v[58:59], v45 offset1:32
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(1)
	v_bfe_u32 v5, v50, 13, 1
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v57, v36, v57, s[4:5]
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	v_bfe_u32 v36, v51, 13, 1
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v5, v50, v5, s56
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[6:7], v[8:9], v[1:4] lit
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v15, v15, v60, s[20:21]
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v36, v51, v36, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v50, v50
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v50, 0x400000, v50
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v5, 0xffffe000, v5
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[10:11], v[12:13], v[1:4] lit
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e64 s[4:5], v51, v51
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v51, 0x400000, v51
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e32 v50, v5, v50, vcc
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v5, v59, 13, 1
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[14:15], v[16:17], v[1:4] lit
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v51, v36, v51, s[4:5]
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v5, v59, v5, s56
	.loc	1 73 11                         ; qk-native-matrix.ttir:73:11
	v_bfe_u32 v36, v58, 13, 1
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[18:19], v[20:21], v[1:4] lit
	.loc	1 75 11                         ; qk-native-matrix.ttir:75:11
	v_add3_u32 v36, v58, v36, s56
	.loc	1 77 11                         ; qk-native-matrix.ttir:77:11
	v_cmp_u_f32_e32 vcc, v58, v58
	v_cmp_u_f32_e64 s[4:5], v59, v59
	.loc	1 78 11                         ; qk-native-matrix.ttir:78:11
	v_or_b32_e32 v45, 0x400000, v58
	v_or_b32_e32 v58, 0x400000, v59
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v5, 0xffffe000, v5
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[22:23], v[24:25], v[1:4] lit
	.loc	1 69 11                         ; qk-native-matrix.ttir:69:11
	v_cndmask_b32_e64 v31, v31, v73, s[24:25]
	.loc	1 76 11                         ; qk-native-matrix.ttir:76:11
	v_and_b32_e32 v36, 0xffffe000, v36
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e64 v59, v5, v58, s[4:5]
	.loc	1 30 10                         ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v5, s33, v42
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[26:27], v[28:29], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_lshlrev_b32_e32 v7, 3, v0
	.loc	1 79 11                         ; qk-native-matrix.ttir:79:11
	v_cndmask_b32_e32 v58, v36, v45, vcc
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s6, v5
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[30:31], v[32:33], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_lshlrev_b32_e32 v6, 6, v0
	v_and_b32_e32 v7, 0x48, v7
	s_movk_i32 s6, 0x300
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[34:35], v[46:47], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_and_b32_e32 v8, 0xf4, v0
	v_and_or_b32 v6, v6, s6, v7
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[48:49], v[56:57], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_and_b32_e32 v9, 2, v0
	v_xor_b32_e32 v6, v6, v8
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[52:53], v[50:51], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_lshl_or_b32 v6, v9, 9, v6
	.loc	1 81 11                         ; qk-native-matrix.ttir:81:11
	v_mmac_f32_16x16x8_tf32 v[1:4], v[54:55], v[58:59], v[1:4] lit
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	v_add_u32_e32 v7, 0, v6
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_write2st64_b32 v7, v1, v2 offset1:8
	v_xad_u32 v1, v6, 4, 0
	ds_write2st64_b32 v1, v3, v4 offset1:8
	v_lshrrev_b32_e32 v1, 2, v0
	v_mov_b32_e32 v3, 0x104
	v_lshl_or_b32 v0, v0, 11, v1
	v_lshlrev_b32_e32 v1, 1, v9
	v_cndmask_b32_e64 v3, v3, 0, s[0:1]
	s_movk_i32 s0, 0x70
	v_and_or_b32 v1, v43, s0, v1
	v_lshlrev_b32_e32 v2, 4, v44
	v_and_b32_e32 v0, 0x808, v0
	v_xor_b32_e32 v1, v1, v3
	v_or3_b32 v0, v0, v2, v1
	v_add_u32_e32 v3, 0, v0
	v_xor_b32_e32 v0, 0x240, v0
	v_add_u32_e32 v0, 0, v0
	.loc	1 82 11                         ; qk-native-matrix.ttir:82:11
	s_mul_i32 s4, s7, 0x64a5441
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read_b32 v2, v3 offset:128
	ds_read2_b32 v[0:1], v0 offset1:32
	.loc	1 83 11                         ; qk-native-matrix.ttir:83:11
	s_ashr_i32 s5, s4, 31
	s_lshl_b64 s[0:1], s[4:5], 2
	s_add_u32 s4, s54, s0
	s_addc_u32 s5, s55, s1
	.loc	1 92 11                         ; qk-native-matrix.ttir:92:11
	s_and_b64 s[6:7], vcc, s[2:3]
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_and_saveexec_b64 s[0:1], s[6:7]
	s_cbranch_execz .LBB0_36
; %bb.35:
	.loc	1 0 5 is_stmt 0                 ; qk-native-matrix.ttir:0:5
	s_movk_i32 s6, 0x2821
	v_mul_lo_u32 v4, v5, s6
	v_mov_b32_e32 v6, s5
	v_ashrrev_i32_e32 v5, 31, v4
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32_e32 v4, vcc, s4, v4
	v_addc_co_u32_e32 v5, vcc, v6, v5, vcc
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	ds_read_b32 v6, v3
	v_add_co_u32_e32 v3, vcc, v4, v39
	v_addc_co_u32_e32 v4, vcc, v5, v40, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dword v[3:4], v6, off
.LBB0_36:
	.loc	1 0 5                           ; qk-native-matrix.ttir:0:5
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or3_b32 v3, v42, s33, 8
	s_movk_i32 s6, 0x2821
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s6, v3
	.loc	1 92 11                         ; qk-native-matrix.ttir:92:11
	s_and_b64 s[8:9], vcc, s[2:3]
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_and_saveexec_b64 s[0:1], s[8:9]
	s_cbranch_execz .LBB0_38
; %bb.37:
	.loc	1 84 11                         ; qk-native-matrix.ttir:84:11
	v_mul_lo_u32 v3, v3, s6
	.loc	1 86 11                         ; qk-native-matrix.ttir:86:11
	v_mov_b32_e32 v5, s5
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_co_u32_e32 v6, vcc, s4, v3
	v_addc_co_u32_e32 v5, vcc, v5, v4, vcc
	.loc	1 89 11                         ; qk-native-matrix.ttir:89:11
	v_lshlrev_b64 v[3:4], 2, v[37:38]
	v_add_co_u32_e32 v3, vcc, v6, v3
	v_addc_co_u32_e32 v4, vcc, v5, v4, vcc
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_waitcnt lgkmcnt(0)
	global_store_dword v[3:4], v0, off
.LBB0_38:
	.loc	1 0 5 is_stmt 0                 ; qk-native-matrix.ttir:0:5
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	s_waitcnt lgkmcnt(0)
	v_or3_b32 v0, v42, s33, 16
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s6, v0
	.loc	1 92 11                         ; qk-native-matrix.ttir:92:11
	s_and_b64 s[6:7], vcc, s[2:3]
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_and_saveexec_b64 s[0:1], s[6:7]
	s_cbranch_execz .LBB0_40
; %bb.39:
	.loc	1 0 5 is_stmt 0                 ; qk-native-matrix.ttir:0:5
	s_movk_i32 s6, 0x2821
	.loc	1 84 11 is_stmt 1               ; qk-native-matrix.ttir:84:11
	v_mul_lo_u32 v3, v0, s6
	.loc	1 86 11                         ; qk-native-matrix.ttir:86:11
	v_mov_b32_e32 v0, s5
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_co_u32_e32 v5, vcc, s4, v3
	v_addc_co_u32_e32 v0, vcc, v0, v4, vcc
	.loc	1 89 11                         ; qk-native-matrix.ttir:89:11
	v_lshlrev_b64 v[3:4], 2, v[37:38]
	v_add_co_u32_e32 v3, vcc, v5, v3
	v_addc_co_u32_e32 v4, vcc, v0, v4, vcc
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	global_store_dword v[3:4], v2, off
.LBB0_40:
	.loc	1 0 5 is_stmt 0                 ; qk-native-matrix.ttir:0:5
	s_or_b64 exec, exec, s[0:1]
	.loc	1 30 10 is_stmt 1               ; qk-native-matrix.ttir:30:10
	v_or_b32_e32 v0, s33, v41
	s_movk_i32 s0, 0x2821
	.loc	1 46 11                         ; qk-native-matrix.ttir:46:11
	v_cmp_gt_i32_e32 vcc, s0, v0
	.loc	1 92 11                         ; qk-native-matrix.ttir:92:11
	s_and_b64 s[2:3], vcc, s[2:3]
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	s_and_saveexec_b64 s[6:7], s[2:3]
	s_cbranch_execz .LBB0_42
; %bb.41:
	.loc	1 84 11                         ; qk-native-matrix.ttir:84:11
	v_mul_lo_u32 v2, v0, s0
	.loc	1 86 11                         ; qk-native-matrix.ttir:86:11
	v_mov_b32_e32 v0, s5
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_add_co_u32_e32 v4, vcc, s4, v2
	v_addc_co_u32_e32 v0, vcc, v0, v3, vcc
	.loc	1 89 11                         ; qk-native-matrix.ttir:89:11
	v_lshlrev_b64 v[2:3], 2, v[37:38]
	v_add_co_u32_e32 v2, vcc, v4, v2
	v_addc_co_u32_e32 v3, vcc, v0, v3, vcc
	.loc	1 93 5                          ; qk-native-matrix.ttir:93:5
	global_store_dword v[2:3], v1, off
.LBB0_42:
	.loc	1 94 5                          ; qk-native-matrix.ttir:94:5
	s_endpgm
.Ltmp0:
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel gencast_qk_flagtree
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 76
		.amdhsa_next_free_sgpr 57
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_reserve_xnack_mask 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_bf16_overflow 0
		.amdhsa_bf8_overflow 1
		.amdhsa_fp8_overflow 1
		.amdhsa_bf16_denorm_mode 3
		.amdhsa_load_store_out_of_order 0
		.amdhsa_matrix_excp 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	gencast_qk_flagtree, .Lfunc_end0-gencast_qk_flagtree
	.cfi_endproc
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 6744
; NumSgprs: 59
; NumVgprs: 76
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 7
; VGPRBlocks: 18
; NumSGPRsForWavesPerEU: 59
; NumVGPRsForWavesPerEU: 76
; Occupancy: 3
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX938:BF16_OVFL: 0
; COMPUTE_PGM_RSRC3_GFX938:BF8_OVFL: 1
; COMPUTE_PGM_RSRC3_GFX938:FP8_OVFL: 1
; COMPUTE_PGM_RSRC3_GFX938:BF16_DENORM: 3
	.section	.debug_abbrev
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	0                               ; DW_CHILDREN_no
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.ascii	"\211|"                         ; DW_AT_LLVM_augmentation
	.byte	14                              ; DW_FORM_strp
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x23 DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
	.long	.Linfo_string3                  ; DW_AT_LLVM_augmentation
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
.Ldebug_info_end0:
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0
.Linfo_string1:
	.asciz	"qk-native-matrix.ttir"         ; string offset=7
.Linfo_string2:
	.asciz	"/experiment/compile-a1"        ; string offset=29
.Linfo_string3:
	.asciz	"[llvm:v0.0]"                   ; string offset=52
	.section	".note.GNU-stack"
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 256
    .name:           gencast_qk_flagtree
    .private_segment_fixed_size: 0
    .sgpr_count:     59
    .sgpr_spill_count: 0
    .symbol:         gencast_qk_flagtree.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     76
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx938:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line
.Lline_table_start0:
