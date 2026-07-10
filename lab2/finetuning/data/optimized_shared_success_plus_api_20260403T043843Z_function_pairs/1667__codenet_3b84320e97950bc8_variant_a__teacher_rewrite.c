/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1667
 * Dataset record id: teacher::codenet_3b84320e97950bc8_variant_a::grounded_direct_v1
 * sample_id: codenet_3b84320e97950bc8_variant_a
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
int score_displaced_matches(const int *x, const int *y, int n, int stride, int *per_index_score) {
    int total = 0;
    if (!x || !y || !per_index_score || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        per_index_score[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int local = 0;
        int xi = x[i];
        int start = i % stride;

        for (int j = start; j < n; j += stride) {
            if (j != i && xi == y[j]) {
                ++local;
            }
        }

        if (local > 0) {
            per_index_score[i] = local;
            total += local;
        } else if (xi == y[i]) {
            per_index_score[i] = -1;
            total -= 1;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_displaced_matches(const int *x, const int *y, int n, int stride, int *per_index_score)
{
    int total = 0;
    if (!x || !y || !per_index_score || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(per_index_score + i, vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int r_limit = stride < n ? stride : n;
    for (int r = 0; r < r_limit; ++r) {
        int rem = n - r;
        int count = (rem + stride - 1) / stride;
        const int *y_r = y + r;

        for (int t = 0; t < count; ++t) {
            int i = r + t * stride;
            int xi = x[i];

            int matches = 0;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vacc = vzero;

            int k = 0;
            for (; k + (int)vl <= count; k += (int)vl) {
                vint32m1_t vy = __riscv_vlse32_v_i32m1(y_r + k * stride, byte_stride, vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vy, xi, vl);
                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
            }

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            matches = __riscv_vmv_x_s_i32m1_i32(vsum);

            for (; k < count; ++k) {
                if (y_r[k * stride] == xi) {
                    ++matches;
                }
            }

            int self = (xi == y[i]) ? 1 : 0;
            int local = matches - self;

            if (local > 0) {
                per_index_score[i] = local;
                total += local;
            } else if (self) {
                per_index_score[i] = -1;
                total -= 1;
            }
        }
    }

    return total;
}
