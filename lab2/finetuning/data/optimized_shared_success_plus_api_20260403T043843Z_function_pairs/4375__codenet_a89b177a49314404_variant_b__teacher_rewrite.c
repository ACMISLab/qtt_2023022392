/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4375
 * Dataset record id: teacher::codenet_a89b177a49314404_variant_b::grounded_direct_v1
 * sample_id: codenet_a89b177a49314404_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int block_neighborhood_match(const int *a, const int *b, int rows, int cols, int stride) {
    if (!a || !b || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int matched = 0;
    for (int br = 1; br < rows - 1; br += 2) {
        for (int bc = 1; bc < cols - 1; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows - 1) r_end = rows - 1;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum_a = 0;
                    int sum_b = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * stride + (c - 1);
                        for (int dc = 0; dc < 3; ++dc) {
                            sum_a += a[base + dc];
                            sum_b += b[base + dc];
                        }
                    }

                    if (sum_a == sum_b) {
                        ++matched;
                    }
                }
            }
        }
    }

    return matched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_match(const int *a, const int *b, int rows, int cols, int stride)
{
    if (!a || !b || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    size_t vl_base = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl_base);

    for (int r = 1; r < rows - 1; ++r) {
        const int *a_m1 = a + (r - 1) * stride;
        const int *a_0 = a + r * stride;
        const int *a_p1 = a + (r + 1) * stride;
        const int *b_m1 = b + (r - 1) * stride;
        const int *b_0 = b + r * stride;
        const int *b_p1 = b + (r + 1) * stride;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(a_m1 + (c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(a_m1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(a_m1 + (c + 1), vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(b_m1 + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(b_m1 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(b_m1 + (c + 1), vl);

            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl), a2, vl);
            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl);

            a0 = __riscv_vle32_v_i32m1(a_0 + (c - 1), vl);
            a1 = __riscv_vle32_v_i32m1(a_0 + c, vl);
            a2 = __riscv_vle32_v_i32m1(a_0 + (c + 1), vl);
            b0 = __riscv_vle32_v_i32m1(b_0 + (c - 1), vl);
            b1 = __riscv_vle32_v_i32m1(b_0 + c, vl);
            b2 = __riscv_vle32_v_i32m1(b_0 + (c + 1), vl);

            sum_a = __riscv_vadd_vv_i32m1(sum_a,
                                          __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl), a2, vl),
                                          vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b,
                                          __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl),
                                          vl);

            a0 = __riscv_vle32_v_i32m1(a_p1 + (c - 1), vl);
            a1 = __riscv_vle32_v_i32m1(a_p1 + c, vl);
            a2 = __riscv_vle32_v_i32m1(a_p1 + (c + 1), vl);
            b0 = __riscv_vle32_v_i32m1(b_p1 + (c - 1), vl);
            b1 = __riscv_vle32_v_i32m1(b_p1 + c, vl);
            b2 = __riscv_vle32_v_i32m1(b_p1 + (c + 1), vl);

            sum_a = __riscv_vadd_vv_i32m1(sum_a,
                                          __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl), a2, vl),
                                          vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b,
                                          __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl),
                                          vl);

            vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(sum_a, sum_b, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, eq, vl);
            vcount = __riscv_vadd_vv_i32m1_tu(vcount, vcount, vflag, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl_base);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vinit, vl_base);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
