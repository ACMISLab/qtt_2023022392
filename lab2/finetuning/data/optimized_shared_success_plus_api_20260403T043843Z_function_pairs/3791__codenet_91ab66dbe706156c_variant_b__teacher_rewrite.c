/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3791
 * Dataset record id: teacher::codenet_91ab66dbe706156c_variant_b::grounded_direct_v1
 * sample_id: codenet_91ab66dbe706156c_variant_b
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
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *out) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int cur = matrix[nr * cols + nc];
                    int is_prime = 1;
                    if (cur <= 1) {
                        is_prime = 0;
                    } else {
                        for (int i = 2; i * i <= cur; ++i) {
                            if (cur % i == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        acc += cur;
                    }
                }
            }
            out[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *out) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int has_lr = (cols > 1);
    const int cols_m1 = cols - 1;

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vz, vl);
            c += (int)vl;
        }
    }

    int prime_row[cols];
    for (int nr = 0; nr < rows; ++nr) {
        const int *src_row = matrix + nr * cols;
        for (int c = 0; c < cols; ++c) {
            int cur = src_row[c];
            int is_prime = 1;
            if (cur <= 1) {
                is_prime = 0;
            } else {
                for (int i = 2; i * i <= cur; ++i) {
                    if (cur % i == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            prime_row[c] = is_prime ? cur : 0;
        }

        int tr_start = nr - 1;
        if (tr_start < 0) tr_start = 0;
        int tr_end = nr + 1;
        if (tr_end >= rows) tr_end = rows - 1;

        for (int tr = tr_start; tr <= tr_end; ++tr) {
            int *out_row = out + tr * cols;

            int c0 = 0;
            while (c0 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
                vint32m1_t vo = __riscv_vle32_v_i32m1((const int32_t *)(out_row + c0), vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prime_row + c0), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(vo, vp, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c0), vs, vl);
                c0 += (int)vl;
            }

            if (has_lr) {
                int c1 = 1;
                while (c1 < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
                    vint32m1_t vo = __riscv_vle32_v_i32m1((const int32_t *)(out_row + c1), vl);
                    vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prime_row + (c1 - 1)), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vo, vp, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c1), vs, vl);
                    c1 += (int)vl;
                }

                int c2 = 0;
                while (c2 < cols_m1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_m1 - c2));
                    vint32m1_t vo = __riscv_vle32_v_i32m1((const int32_t *)(out_row + c2), vl);
                    vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prime_row + (c2 + 1)), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vo, vp, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c2), vs, vl);
                    c2 += (int)vl;
                }
            }
        }
    }
}
