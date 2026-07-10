/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1094
 * Dataset record id: teacher::codenet_26d623b68e2f18e5_variant_b::grounded_direct_v1
 * sample_id: codenet_26d623b68e2f18e5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void build_digit_guided_stencil(unsigned int k, int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    int digits[16];
    int dn = 0;
    unsigned int t = k;

    if (t == 0u) {
        digits[dn++] = 0;
    } else {
        while (t > 0u && dn < 16) {
            digits[dn++] = (int)(t % 10u);
            t /= 10u;
        }
    }

    int left = 0;
    int right = dn - 1;
    while (left < right) {
        int tmp = digits[left];
        digits[left] = digits[right];
        digits[right] = tmp;
        left++;
        right--;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int acc = 0;
            int di = -1;
            while (di <= 1) {
                int dj = -1;
                while (dj <= 1) {
                    int ni = i + di;
                    int nj = j + dj;
                    if (ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                        int tap = (di + 1) * 3 + (dj + 1);
                        int w = digits[tap % dn] + 1;
                        acc += in[ni][nj] * w;
                    }
                    dj++;
                }
                di++;
            }
            out[i][j] = acc;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_digit_guided_stencil(unsigned int k, int rows, int cols, const int in[rows][cols], int out[rows][cols])
{
    int digits[16];
    int dn = 0;
    unsigned int t = k;

    if (t == 0u) {
        digits[dn++] = 0;
    } else {
        while (t > 0u && dn < 16) {
            digits[dn++] = (int)(t % 10u);
            t /= 10u;
        }
    }

    for (int left = 0, right = dn - 1; left < right; ++left, --right) {
        int tmp = digits[left];
        digits[left] = digits[right];
        digits[right] = tmp;
    }

    int wtab[9];
    for (int tap = 0; tap < 9; ++tap) {
        wtab[tap] = digits[tap % dn] + 1;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int acc = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if ((unsigned)ni >= (unsigned)rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if ((unsigned)nj >= (unsigned)cols) {
                            continue;
                        }
                        int tap = (di + 1) * 3 + (dj + 1);
                        acc += in[ni][nj] * wtab[tap];
                    }
                }
                out[i][j] = acc;
            }
        }
        return;
    }

    const int w0 = wtab[0];
    const int w1 = wtab[1];
    const int w2 = wtab[2];
    const int w3 = wtab[3];
    const int w4 = wtab[4];
    const int w5 = wtab[5];
    const int w6 = wtab[6];
    const int w7 = wtab[7];
    const int w8 = wtab[8];

    for (int j = 0; j < cols; ++j) {
        int acc = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = 0 + di;
            if ((unsigned)ni >= (unsigned)rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if ((unsigned)nj >= (unsigned)cols) {
                    continue;
                }
                int tap = (di + 1) * 3 + (dj + 1);
                acc += in[ni][nj] * wtab[tap];
            }
        }
        out[0][j] = acc;
    }

    for (int j = 0; j < cols; ++j) {
        int acc = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = (rows - 1) + di;
            if ((unsigned)ni >= (unsigned)rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if ((unsigned)nj >= (unsigned)cols) {
                    continue;
                }
                int tap = (di + 1) * 3 + (dj + 1);
                acc += in[ni][nj] * wtab[tap];
            }
        }
        out[rows - 1][j] = acc;
    }

    for (int i = 1; i < rows - 1; ++i) {
        {
            int j = 0;
            int acc = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    int tap = (di + 1) * 3 + (dj + 1);
                    acc += in[ni][nj] * wtab[tap];
                }
            }
            out[i][j] = acc;
        }

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)&in[i - 1][j - 1], vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)&in[i - 1][j], vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)&in[i - 1][j + 1], vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)&in[i][j - 1], vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)&in[i][j], vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)&in[i][j + 1], vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)&in[i + 1][j - 1], vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)&in[i + 1][j], vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)&in[i + 1][j + 1], vl);

            vint32m1_t sum = __riscv_vmul_vx_i32m1(a0, w0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(a1, w1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(a2, w2, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(b0, w3, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(b1, w4, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(b2, w5, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(c0, w6, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(c1, w7, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(c2, w8, vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)&out[i][j], sum, vl);
            j += (int)vl;
        }

        {
            int jlast = cols - 1;
            int acc = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = jlast + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    int tap = (di + 1) * 3 + (dj + 1);
                    acc += in[ni][nj] * wtab[tap];
                }
            }
            out[i][jlast] = acc;
        }
    }
}
