/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2029
 * Dataset record id: teacher::codenet_49549d7e2b308844_variant_a::grounded_direct_v1
 * sample_id: codenet_49549d7e2b308844_variant_a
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
int compute_displaced_match_cost(const int *a, const int *b, int n, int stride)
{
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int cost = 0;
    for (int i = 0; i < n; i += stride) {
        int current = *(a + i);
        int same_pos_hit = 0;

        for (int j = 0; j < n; j += stride) {
            if (current == *(b + j)) {
                if (i == j) {
                    same_pos_hit = 1;
                } else {
                    int d = i - j;
                    if (d < 0) {
                        d = -d;
                    }
                    cost += (d <= stride) ? 1 : 2;
                }
            }
        }

        if (!same_pos_hit && current != *(b + i)) {
            cost += 1;
        }
    }

    return cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_displaced_match_cost(const int *a, const int *b, int n, int stride)
{
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int cost = 0;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int ii = 0; ii < count; ++ii) {
        int i = ii * stride;
        int current = a[i];

        if (current != b[i]) {
            cost += 1;
        }

        int adj = 0;
        if (ii > 0 && b[i - stride] == current) {
            adj += 1;
        }
        if (ii + 1 < count && b[i + stride] == current) {
            adj += 1;
        }
        int self = (current == b[i]) ? 1 : 0;

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int jj = 0; jj < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - jj));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(b + jj * stride, byte_stride, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, current, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
            jj += (int)vl;
        }

        vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        int total = 0;
        __riscv_vse32_v_i32m1(&total, r, 1);

        cost += 2 * total - adj - 2 * self;
    }

    return cost;
}
