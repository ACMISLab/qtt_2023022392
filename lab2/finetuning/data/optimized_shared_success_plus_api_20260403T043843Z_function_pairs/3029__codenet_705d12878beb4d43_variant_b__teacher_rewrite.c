/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3029
 * Dataset record id: teacher::codenet_705d12878beb4d43_variant_b::grounded_direct_v1
 * sample_id: codenet_705d12878beb4d43_variant_b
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
int count_dense_neighborhoods(const int *src, int *dst, int rows, int cols, int target_sum) {
    int agreements = 0;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int local_sum = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    local_sum += src[r * cols + c];
                }
            }
            dst[i * cols + j] = local_sum;
            if (local_sum == target_sum) {
                agreements++;
            }
        }
    }

    return agreements;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_neighborhoods(const int *src, int *dst, int rows, int cols, int target_sum)
{
    int agreements = 0;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int local_sum = 0;
                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        local_sum += src[r * cols + c];
                    }
                }
                dst[i * cols + j] = local_sum;
                if (local_sum == target_sum) {
                    agreements++;
                }
            }
        }
        return agreements;
    }

    for (int i = 0; i < rows; ++i) {
        if (i == 0 || i == rows - 1) {
            for (int j = 0; j < cols; ++j) {
                int local_sum = 0;
                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        local_sum += src[r * cols + c];
                    }
                }
                dst[i * cols + j] = local_sum;
                if (local_sum == target_sum) {
                    agreements++;
                }
            }
            continue;
        }

        {
            int j = 0;
            int local_sum = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    local_sum += src[r * cols + c];
                }
            }
            dst[i * cols + j] = local_sum;
            if (local_sum == target_sum) {
                agreements++;
            }
        }

        int j = 1;
        int interior_end = cols - 1;
        const int32_t *row0 = (const int32_t *)(src + (i - 1) * cols);
        const int32_t *row1 = (const int32_t *)(src + i * cols);
        const int32_t *row2 = (const int32_t *)(src + (i + 1) * cols);
        int32_t *drow = (int32_t *)(dst + i * cols);

        while (j < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));

            const int32_t *p0 = row0 + (j - 1);
            const int32_t *p1 = row1 + (j - 1);
            const int32_t *p2 = row2 + (j - 1);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(p0, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(p0 + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(p0 + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(p1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(p1 + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(p2, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(p2 + 2, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);

            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, v12, vl);

            vint32m1_t s2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, v22, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)target_sum, vl);
            agreements += (int)__riscv_vcpop_m_b32(match, vl);

            __riscv_vse32_v_i32m1(drow + j, sum, vl);

            j += (int)vl;
        }

        {
            int local_sum = 0;
            int jj = cols - 1;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = jj + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    local_sum += src[r * cols + c];
                }
            }
            dst[i * cols + jj] = local_sum;
            if (local_sum == target_sum) {
                agreements++;
            }
        }
    }

    return agreements;
}
