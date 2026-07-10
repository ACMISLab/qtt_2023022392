/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4093
 * Dataset record id: teacher::codenet_9d47a324dacbd54e_variant_b::grounded_direct_v1
 * sample_id: codenet_9d47a324dacbd54e_variant_b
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
void compute_prime_window_counts(const int *src, int rows, int cols, int radius, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int rb = 0; rb < rows; rb += 8) {
        int r_end = rb + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 8) {
            int c_end = cb + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int sum = 0;
                    int r0 = r - radius;
                    int r1 = r + radius;
                    int c0 = c - radius;
                    int c1 = c + radius;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    for (int nr = r0; nr <= r1; ++nr) {
                        const int *row_ptr = src + nr * cols;
                        for (int nc = c0; nc <= c1; ++nc) {
                            int x = row_ptr[nc];
                            unsigned int v = (x < 0) ? (unsigned int)(-(long long)x) : (unsigned int)x;
                            int is_prime = 0;

                            if (v == 2u) {
                                is_prime = 1;
                            } else if (v > 2u && (v & 1u)) {
                                is_prime = 1;
                                for (unsigned int d = 3u; d <= v / d; d += 2u) {
                                    if (v % d == 0u) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }

                            sum += is_prime;
                        }
                    }

                    dst[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_prime_window_counts(const int *src, int rows, int cols, int radius, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int rb = 0; rb < rows; rb += 8) {
        int r_end = rb + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 8) {
            int c_end = cb + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int r0 = r - radius;
                    int r1 = r + radius;
                    int c0 = c - radius;
                    int c1 = c + radius;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    __riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    for (int nr = r0; nr <= r1; ++nr) {
                        const int *row_ptr = src + nr * cols;
                        for (int nc = c0; nc <= c1; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - nc + 1));

                            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + nc), vl);
                            vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
                            vint32m1_t vabs_i =
                                __riscv_vmerge_vvm_i32m1(vx, vneg, mask_neg, vl);
                            vuint32m1_t vabs =
                                __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);

                            vbool32_t mask_v2 = __riscv_vmseq_vx_u32m1_b32(vabs, 2u, vl);

                            vuint32m1_t vand1 = __riscv_vand_vx_u32m1(vabs, 1u, vl);
                            vbool32_t mask_even =
                                __riscv_vmseq_vx_u32m1_b32(vand1, 0u, vl);
                            vbool32_t mask_odd = __riscv_vmnot_m_b32(mask_even, vl);

                            vbool32_t mask_lt3 =
                                __riscv_vmsltu_vx_u32m1_b32(vabs, 3u, vl);
                            vbool32_t mask_ge3 = __riscv_vmnot_m_b32(mask_lt3, vl);

                            vbool32_t mask_prime = __riscv_vmand_mm_b32(mask_odd, mask_ge3, vl);

                            for (unsigned int d = 3u; d <= 46340u; d += 2u) {
                                unsigned int d2 = d * d;
                                vbool32_t mask_ge_d2 =
                                    __riscv_vmnot_m_b32(
                                        __riscv_vmsltu_vx_u32m1_b32(vabs, d2, vl), vl);
                                vbool32_t mask_test =
                                    __riscv_vmand_mm_b32(mask_prime, mask_ge_d2, vl);
                                if (__riscv_vcpop_m_b32(mask_test, vl) == 0) {
                                    break;
                                }

                                vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vabs, d, vl);
                                vbool32_t mask_div =
                                    __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
                                vbool32_t mask_comp =
                                    __riscv_vmand_mm_b32(mask_test, mask_div, vl);
                                mask_prime =
                                    __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_comp, vl), vl);
                            }

                            vbool32_t mask_prime_final =
                                __riscv_vmor_mm_b32(mask_prime, mask_v2, vl);

                            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                            vint32m1_t vcnt =
                                __riscv_vmerge_vvm_i32m1(vzero, vone, mask_prime_final, vl);

                            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
                            nc += (int)vl;
                        }
                    }

                    __riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    int32_t sum;
                    __riscv_vse32_v_i32m1(&sum, vred, 1);
                    dst[r * cols + c] = sum;
                }
            }
        }
    }
}
