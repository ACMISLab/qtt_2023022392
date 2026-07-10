/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5614
 * Dataset record id: teacher::codenet_e27619f4972861b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e27619f4972861b9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_nth_true_stride(const int *flags, int a, int j, int d, int n, int limit) {
    int c, cnt = 0, t = 0;
    while (t < limit) {
        c = a + (j * d);
        cnt += flags[c] != 0;
        if (cnt == n) {
            return c;
        }
        ++j;
        ++t;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_nth_true_stride(const int *flags, int a, int j, int d, int n, int limit)
{
    int cnt = 0;
    int t = 0;

    if (limit <= 0) {
        return -1;
    }

    if (d == 1) {
        int base = a + j;
        const int32_t *pflags = (const int32_t *)flags;

        while (t < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - t));
            vint32m1_t v = __riscv_vle32_v_i32m1(pflags + base, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t pop = __riscv_vcpop_m_b32(m, vl);

            if (cnt + (int)pop < n) {
                cnt += (int)pop;
                base += (int)vl;
                t += (int)vl;
                continue;
            }

            if ((int)pop != 0) {
                uint32_t target = (uint32_t)(n - cnt - 1);
                vuint32m1_t vio = __riscv_viota_m_u32m1(m, vl);
                vbool32_t meq = __riscv_vmseq_vx_u32m1_b32(vio, target, vl);
                vbool32_t mhit = __riscv_vmand_mm_b32(meq, m, vl);
                long idx = __riscv_vfirst_m_b32(mhit, vl);
                if (idx >= 0) {
                    return base + (int)idx;
                }
            }

            base += (int)vl;
            t += (int)vl;
        }

        return -1;
    }

    while (t < limit) {
        int c = a + (j * d);
        cnt += flags[c] != 0;
        if (cnt == n) {
            return c;
        }
        ++j;
        ++t;
    }

    return -1;
}
