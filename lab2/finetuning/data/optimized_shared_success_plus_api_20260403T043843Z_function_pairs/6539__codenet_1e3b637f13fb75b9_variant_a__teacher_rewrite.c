/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6539
 * Dataset record id: teacher::codenet_1e3b637f13fb75b9_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1e3b637f13fb75b9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int advance_masked_stride_reduce(const int *data, int n, int stride,
                                 unsigned char *mask, int m,
                                 long long *sum_out) {
    if (!data || !mask || !sum_out || n <= 0 || m <= 1 || stride <= 0) {
        return 0;
    }

    int pivot = -1;
    for (int i = m - 2; i >= 0; --i) {
        if (mask[i] != 0 && mask[i + 1] == 0) {
            pivot = i;
            break;
        }
    }
    if (pivot < 0) {
        return 0;
    }

    int ones_left = 0;
    for (int i = 0; i < pivot; ++i) {
        if (mask[i] != 0) {
            ++ones_left;
        }
    }
    for (int i = 0; i < pivot; ++i) {
        mask[i] = (unsigned char)(i < ones_left ? 1 : 0);
    }
    mask[pivot] = 0;
    mask[pivot + 1] = 1;

    long long total = 0;
    int idx = 0;
    for (int i = 0; i < n; ++i) {
        int v = data[idx];
        if (mask[i % m] != 0) {
            if ((v & 1) == 0) {
                total += (long long)v;
            } else {
                total -= (long long)(v / 2);
            }
        } else if (v > 0) {
            total += (long long)(v / 3);
        }

        idx += stride;
        while (idx >= n) {
            idx -= n;
        }
    }

    *sum_out = total;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int advance_masked_stride_reduce(const int *data, int n, int stride, unsigned char *mask, int m, long long *sum_out)
{
    if (!data || !mask || !sum_out || n <= 0 || m <= 1 || stride <= 0) {
        return 0;
    }

    int pivot = -1;
    for (int i = m - 2; i >= 0; --i) {
        if (mask[i] != 0 && mask[i + 1] == 0) {
            pivot = i;
            break;
        }
    }
    if (pivot < 0) {
        return 0;
    }

    int ones_left = 0;
    for (int i = 0; i < pivot; ++i) {
        if (mask[i] != 0) {
            ++ones_left;
        }
    }
    for (int i = 0; i < pivot; ++i) {
        mask[i] = (unsigned char)(i < ones_left ? 1 : 0);
    }
    mask[pivot] = 0;
    mask[pivot + 1] = 1;

    int stride_mod = stride % n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int vlmax_i = (int)vlmax;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vstride = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride_mod, vlmax);

    int idx = 0;
    int imod = 0;
    int i = 0;
    for (; i + vlmax_i <= n; i += vlmax_i) {
        vuint32m1_t idx_lin = __riscv_vadd_vx_u32m1(vstride, (uint32_t)idx, vlmax);
        vuint32m1_t idx_mod = __riscv_vremu_vx_u32m1(idx_lin, (uint32_t)n, vlmax);
        vuint32m1_t idx_bytes = __riscv_vsll_vx_u32m1(idx_mod, 2, vlmax);
        vint32m1_t vdata = __riscv_vluxei32_v_i32m1((const int32_t *)data, idx_bytes, vlmax);

        vuint32m1_t mi_lin = __riscv_vadd_vx_u32m1(vid, (uint32_t)imod, vlmax);
        vuint32m1_t mi_mod = __riscv_vremu_vx_u32m1(mi_lin, (uint32_t)m, vlmax);
        vuint8mf4_t vmask = __riscv_vluxei32_v_u8mf4(mask, mi_mod, vlmax);

        vbool32_t mon = __riscv_vmsne_vx_u8mf4_b32(vmask, 0, vlmax);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vdata, 1, vlmax);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vlmax);
        vbool32_t modd = __riscv_vmnot_m_b32(meven, vlmax);

        vbool32_t mon_even = __riscv_vmand_mm_b32(mon, meven, vlmax);
        vbool32_t mon_odd = __riscv_vmand_mm_b32(mon, modd, vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdata, 0, vlmax);
        vbool32_t moff = __riscv_vmnot_m_b32(mon, vlmax);
        vbool32_t moff_pos = __riscv_vmand_mm_b32(moff, mpos, vlmax);

        vint32m1_t vdiv2 = __riscv_vdiv_vx_i32m1(vdata, 2, vlmax);
        vint32m1_t vdiv3 = __riscv_vdiv_vx_i32m1(vdata, 3, vlmax);
        vint32m1_t vneg_div2 = __riscv_vneg_v_i32m1(vdiv2, vlmax);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdata, mon_even, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg_div2, mon_odd, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdiv3, moff_pos, vlmax);

        vint64m2_t vcontrib64 = __riscv_vwadd_vx_i64m2(vcontrib, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vlmax);

        if (stride_mod != 0) {
            long long next = (long long)idx + (long long)vlmax_i * (long long)stride_mod;
            next %= (long long)n;
            idx = (int)next;
        }

        imod += vlmax_i;
        if (imod >= m) {
            imod %= m;
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    long long total = __riscv_vmv_x_s_i64m1_i64(vred);

    for (; i < n; ++i) {
        int v = data[idx];
        if (mask[imod] != 0) {
            if ((v & 1) == 0) {
                total += (long long)v;
            } else {
                total -= (long long)(v / 2);
            }
        } else if (v > 0) {
            total += (long long)(v / 3);
        }

        if (stride_mod != 0) {
            idx += stride_mod;
            if (idx >= n) {
                idx -= n;
            }
        }

        ++imod;
        if (imod == m) {
            imod = 0;
        }
    }

    *sum_out = total;
    return 1;
}
