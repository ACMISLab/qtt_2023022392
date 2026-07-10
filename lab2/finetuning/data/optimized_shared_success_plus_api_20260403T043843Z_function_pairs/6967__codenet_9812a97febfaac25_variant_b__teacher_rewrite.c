/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6967
 * Dataset record id: teacher::codenet_9812a97febfaac25_variant_b::grounded_direct_v1
 * sample_id: codenet_9812a97febfaac25_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if ((dr == 0 && dc == 0) || nc < 0 || nc >= cols) {
                        continue;
                    }

                    int number = src[nr * cols + nc];
                    int is_prime = 1;

                    if (number <= 1) {
                        is_prime = 0;
                    } else if (number <= 3) {
                        is_prime = 1;
                    } else if ((number % 2) == 0 || (number % 3) == 0) {
                        is_prime = 0;
                    } else {
                        for (int k = 1; ; ++k) {
                            int d1 = 6 * k - 1;
                            int d2 = 6 * k + 1;
                            if ((long long)d1 * (long long)d1 > number) {
                                break;
                            }
                            if ((number % d1) == 0 || (number % d2) == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        sum += number;
                    }
                }
            }

            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if ((dr == 0 && dc == 0) || nc < 0 || nc >= cols) {
                        continue;
                    }

                    int number = src[nr * cols + nc];
                    int is_prime = 1;

                    if (number <= 1) {
                        is_prime = 0;
                    } else if (number <= 3) {
                        is_prime = 1;
                    } else if ((number % 2) == 0 || (number % 3) == 0) {
                        is_prime = 0;
                    } else {
                        for (int k = 1;; ++k) {
                            int d1 = 6 * k - 1;
                            int d2 = 6 * k + 1;
                            if ((long long)d1 * (long long)d1 > number) {
                                break;
                            }
                            if ((number % d1) == 0 || (number % d2) == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        sum += number;
                    }
                }
            }

            dst[r * cols + c] = sum;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = src + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }

                    const int *nbr_ptr = row_ptr + c + dc;
                    vint32m1_t vnbr = __riscv_vle32_v_i32m1((const int32_t *)nbr_ptr, vl);
                    vint32m1_t v = vnbr;
                    vbool32_t gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t le3 = __riscv_vmsle_vx_i32m1_b32(v, 3, vl);
                    vbool32_t gt3 = __riscv_vmsgt_vx_i32m1_b32(v, 3, vl);

                    vint32m1_t v1 = __riscv_vand_vx_i32m1(v, 1, vl);
                    vbool32_t even = __riscv_vmseq_vx_i32m1_b32(v1, 0, vl);
                    vint32m1_t v3 = __riscv_vmv_v_x_i32m1(3, vl);
                    vint32m1_t rem3 = __riscv_vrem_vv_i32m1(v, v3, vl);
                    vbool32_t div3 = __riscv_vmseq_vx_i32m1_b32(rem3, 0, vl);

                    vbool32_t bad23 = __riscv_vmor_mm_b32(even, div3, vl);
                    bad23 = __riscv_vmand_mm_b32(bad23, gt3, vl);

                    vbool32_t prime_small = __riscv_vmand_mm_b32(gt1, le3, vl);
                    vbool32_t prime_gt3 = __riscv_vmand_mm_b32(gt3, __riscv_vmnot_m_b32(bad23, vl), vl);
                    vbool32_t prime = __riscv_vmor_mm_b32(prime_small, prime_gt3, vl);

                    for (int d1 = 5;; d1 += 6) {
                        int d1sq = d1 * d1;
                        vbool32_t need = __riscv_vmsge_vx_i32m1_b32(v, d1sq, vl);
                        need = __riscv_vmand_mm_b32(need, prime_gt3, vl);
                        if (__riscv_vfirst_m_b32(need, vl) < 0) {
                            break;
                        }

                        vint32m1_t vd1 = __riscv_vmv_v_x_i32m1(d1, vl);
                        vint32m1_t vd2 = __riscv_vmv_v_x_i32m1(d1 + 2, vl);
                        vint32m1_t r1 = __riscv_vrem_vv_i32m1(v, vd1, vl);
                        vint32m1_t r2 = __riscv_vrem_vv_i32m1(v, vd2, vl);
                        vbool32_t z1 = __riscv_vmseq_vx_i32m1_b32(r1, 0, vl);
                        vbool32_t z2 = __riscv_vmseq_vx_i32m1_b32(r2, 0, vl);
                        vbool32_t div = __riscv_vmor_mm_b32(z1, z2, vl);
                        div = __riscv_vmand_mm_b32(div, need, vl);

                        if (__riscv_vfirst_m_b32(div, vl) >= 0) {
                            vbool32_t keep = __riscv_vmnot_m_b32(div, vl);
                            prime_gt3 = __riscv_vmand_mm_b32(prime_gt3, keep, vl);
                            prime = __riscv_vmand_mm_b32(prime, keep, vl);
                        }
                    }

                    vbool32_t nonprime = __riscv_vmnot_m_b32(prime, vl);
                    vint32m1_t vcontrib = __riscv_vmerge_vxm_i32m1(v, 0, nonprime, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), vsum, vl);
            c += (int)vl;
        }
    }
}
