/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7259
 * Dataset record id: teacher::codenet_387fc3e51c803310_variant_a::grounded_direct_v1
 * sample_id: codenet_387fc3e51c803310_variant_a
 * split: test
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
int dampen_periodic_bins(int *bins, const unsigned char *seed_mask, int n, int from, int to, int damp) {
    int i;
    int total = 0;

    if (!bins || !seed_mask || n <= 0) {
        return 0;
    }
    if (from < 0) {
        from = 0;
    }
    if (to >= n) {
        to = n - 1;
    }
    if (from > to) {
        return 0;
    }
    if (damp < 0) {
        damp = -damp;
    }

    for (i = from + 1; i <= to && (long long)i * (long long)i <= to; ++i) {
        if (seed_mask[i] != 0) {
            int j;
            for (j = i + i; j <= to; j += i) {
                if (bins[j] > 0) {
                    int v = bins[j] - damp;
                    bins[j] = (v > 0) ? v : 0;
                }
            }
        }
    }

    for (i = from; i <= to; ++i) {
        if (bins[i] > 0) {
            total += bins[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dampen_periodic_bins(int *bins, const unsigned char *seed_mask, int n, int from, int to, int damp)
{
    int i;
    int total = 0;

    if (!bins || !seed_mask || n <= 0) {
        return 0;
    }
    if (from < 0) {
        from = 0;
    }
    if (to >= n) {
        to = n - 1;
    }
    if (from > to) {
        return 0;
    }
    if (damp < 0) {
        damp = -damp;
    }

    for (i = from + 1; i <= to && (long long)i * (long long)i <= to; ++i) {
        if (seed_mask[i] != 0) {
            int j;
            for (j = i + i; j <= to; j += i) {
                if (bins[j] > 0) {
                    int v = bins[j] - damp;
                    bins[j] = (v > 0) ? v : 0;
                }
            }
        }
    }

    {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (i = from; i <= to; i += (int)vlmax) {
            size_t remaining = (size_t)(to - i + 1);
            vbool32_t m_in =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
            vint32m1_t vb =
                __riscv_vle32_v_i32m1_tum(m_in, vzero, (const int32_t *)(bins + i), vlmax);
            vbool32_t m_le0 = __riscv_vmsle_vx_i32m1_b32(vb, 0, vlmax);
            vint32m1_t vpos = __riscv_vmerge_vxm_i32m1(vb, 0, m_le0, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vlmax);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t tmp[1];
        __riscv_vse32_v_i32m1(tmp, vsum, 1);
        total = (int)tmp[0];
    }

    return total;
}
