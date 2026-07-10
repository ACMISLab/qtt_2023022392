/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0535
 * Dataset record id: teacher::codenet_1114b04b73439e73_variant_b::grounded_direct_v1
 * sample_id: codenet_1114b04b73439e73_variant_b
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
int smooth_matrix_3x3(const int *src, int *dst, int rows, int cols) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int peak = src[0];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            int cnt = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++cnt;
                }
            }

            int value = sum / cnt;
            dst[i * cols + j] = value;
            if (value > peak) {
                peak = value;
            }
        }
    }

    return peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_3x3(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int peak = src[0];

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int sum = 0;
                int cnt = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    const int *row_ptr = src + ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        sum += row_ptr[nj];
                        ++cnt;
                    }
                }
                int value = sum / cnt;
                dst[i * cols + j] = value;
                if (value > peak) {
                    peak = value;
                }
            }
        }
        return peak;
    }

    {
        int i = 0;
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++cnt;
                }
            }
            int value = sum / cnt;
            dst[i * cols + j] = value;
            if (value > peak) {
                peak = value;
            }
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        const int *row_up = src + (i - 1) * cols;
        const int *row_mid = src + i * cols;
        const int *row_dn = src + (i + 1) * cols;
        int *row_out = dst + i * cols;

        {
            int j = 0;
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++cnt;
                }
            }
            int value = sum / cnt;
            row_out[j] = value;
            if (value > peak) {
                peak = value;
            }
        }

        int j = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vtmp;

            vtmp = __riscv_vle32_v_i32m1(row_up + j - 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_up + j, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_up + j + 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);

            vtmp = __riscv_vle32_v_i32m1(row_mid + j - 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_mid + j, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_mid + j + 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);

            vtmp = __riscv_vle32_v_i32m1(row_dn + j - 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_dn + j, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            vtmp = __riscv_vle32_v_i32m1(row_dn + j + 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);

            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
            __riscv_vse32_v_i32m1(row_out + j, vavg, vl);

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(peak, vl);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vavg, vinit, vl);
            int block_peak = __riscv_vmv_x_s_i32m1_i32(vred);
            if (block_peak > peak) {
                peak = block_peak;
            }

            j += (int)vl;
            remaining -= (int)vl;
        }

        {
            int jj = cols - 1;
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = jj + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++cnt;
                }
            }
            int value = sum / cnt;
            row_out[jj] = value;
            if (value > peak) {
                peak = value;
            }
        }
    }

    {
        int i = rows - 1;
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++cnt;
                }
            }
            int value = sum / cnt;
            dst[i * cols + j] = value;
            if (value > peak) {
                peak = value;
            }
        }
    }

    return peak;
}
