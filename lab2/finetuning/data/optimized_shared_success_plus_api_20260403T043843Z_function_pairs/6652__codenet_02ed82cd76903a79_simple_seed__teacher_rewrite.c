/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6652
 * Dataset record id: teacher::codenet_02ed82cd76903a79_simple_seed::grounded_direct_v1
 * sample_id: codenet_02ed82cd76903a79_simple_seed
 * split: val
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
int solve(const int *a, int n, int k) {
    int prev_sum = 0;
    for (int i = 0; i < k; ++i) {
        prev_sum += a[i];
    }
    int max_sum = prev_sum;
    int best_pos = 0;
    for (int i = k; i < n; ++i) {
        prev_sum += a[i] - a[i - k];
        if (prev_sum > max_sum) {
            max_sum = prev_sum;
            best_pos = i - k + 1;
        }
    }
    return best_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, int n, int k)
{
    int prev_sum = 0;

    {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < k;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, va, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        prev_sum = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    }

    int max_sum = prev_sum;
    int best_pos = 0;

    for (int i = k; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vnew = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(a + (i - k)), vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vnew, vold, vl);

        vint32m1_t vprefix = vdelta;
        vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vzeros, vprefix, shift, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshifted, vl);
        }

        vint32m1_t vsums = __riscv_vadd_vx_i32m1(vprefix, prev_sum, vl);

        vint32m1_t vmaxred = __riscv_vredmax_vs_i32m1_i32m1(vsums, vsums, vl);
        int block_max = (int)__riscv_vmv_x_s_i32m1_i32(vmaxred);

        if (block_max > max_sum) {
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsums, (int32_t)block_max, vl);
            long idx = __riscv_vfirst_m_b32(meq, vl);
            if (idx >= 0) {
                max_sum = block_max;
                best_pos = (i + (int)idx) - k + 1;
            }
        }

        vint32m1_t vdsum = __riscv_vredsum_vs_i32m1_i32m1(vdelta, vzeros, vl);
        prev_sum += (int)__riscv_vmv_x_s_i32m1_i32(vdsum);

        i += (int)vl;
    }

    return best_pos;
}
