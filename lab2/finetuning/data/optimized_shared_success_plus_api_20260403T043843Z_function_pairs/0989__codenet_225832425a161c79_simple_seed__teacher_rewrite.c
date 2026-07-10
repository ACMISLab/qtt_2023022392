/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0989
 * Dataset record id: teacher::codenet_225832425a161c79_simple_seed::grounded_direct_v1
 * sample_id: codenet_225832425a161c79_simple_seed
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
int sum_block_range(const int *A, const int *buckets, int B, int l, int r) {
    int res = 0;
    while (l < r) {
        if (l % B == 0 && l + B <= r) {
            res += buckets[l / B];
            l += B;
        } else {
            res += A[l];
            l++;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_block_range(const int *A, const int *buckets, int B, int l, int r)
{
    if (l >= r) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (B <= 0) {
        int i = l;
        while (i < r) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(A + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, va, vl);
            i += (int)vl;
        }
    } else {
        int cur = l;

        int rem = cur % B;
        if (rem != 0) {
            int delta = B - rem;
            if (delta > r - cur) {
                delta = r - cur;
            }

            int i = 0;
            while (i < delta) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(delta - i));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(A + cur + i), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, va, vl);
                i += (int)vl;
            }
            cur += delta;
        }

        int len = r - cur;
        int full_blocks = len / B;
        if (full_blocks > 0) {
            int block_idx = cur / B;
            int i = 0;
            while (i < full_blocks) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(full_blocks - i));
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(buckets + block_idx + i), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vb, vl);
                i += (int)vl;
            }
            cur += full_blocks * B;
        }

        int tail = r - cur;
        int i = 0;
        while (i < tail) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(tail - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(A + cur + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, va, vl);
            i += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vs);
}
