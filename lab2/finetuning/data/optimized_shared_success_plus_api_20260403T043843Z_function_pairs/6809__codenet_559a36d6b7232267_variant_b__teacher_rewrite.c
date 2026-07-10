/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6809
 * Dataset record id: teacher::codenet_559a36d6b7232267_variant_b::grounded_direct_v1
 * sample_id: codenet_559a36d6b7232267_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void matrix_run_block_transform(const unsigned char *input, int rows, int cols, int rounds, unsigned char *output)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    if (rounds < 0) {
        rounds = 0;
    }

    unsigned char current[rows][cols];
    unsigned char encoded[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            current[r][c] = input[r * cols + c];
        }
    }

    for (int iter = 0; iter < rounds; ++iter) {
        for (int r = 0; r < rows; ++r) {
            int j = 0;
            int k = 0;

            while (j < cols) {
                unsigned char v = current[r][j];
                int run = 1;

                while (j + run < cols && current[r][j + run] == v) {
                    ++run;
                }

                if (k < cols) {
                    encoded[r][k++] = (unsigned char)(run > 255 ? 255 : run);
                }
                if (k < cols) {
                    encoded[r][k++] = v;
                }

                j += run;
            }

            while (k < cols) {
                encoded[r][k++] = 0;
            }
        }

        for (int br = 0; br < rows; br += 2) {
            for (int bc = 0; bc < cols; bc += 2) {
                int sum = 0;
                int cnt = 0;

                for (int r = br; r < br + 2 && r < rows; ++r) {
                    for (int c = bc; c < bc + 2 && c < cols; ++c) {
                        sum += encoded[r][c];
                        ++cnt;
                    }
                }

                int avg = cnt ? (sum / cnt) : 0;

                for (int r = br; r < br + 2 && r < rows; ++r) {
                    for (int c = bc; c < bc + 2 && c < cols; ++c) {
                        current[r][c] = (unsigned char)((encoded[r][c] + avg) / 2);
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = current[r][c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_run_block_transform(const unsigned char *input, int rows, int cols, int rounds, unsigned char *output)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    if (rounds < 0) {
        rounds = 0;
    }

    int current[rows][cols];
    int encoded[rows][cols];
    const unsigned long vl2_e32m1 = __riscv_vsetvl_e32m1(2);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            current[r][c] = (int)input[r * cols + c];
        }
    }

    for (int iter = 0; iter < rounds; ++iter) {
        for (int r = 0; r < rows; ++r) {
            int j = 0;
            int k = 0;

            while (j < cols) {
                int v = current[r][j];
                int run = 1;

                while (j + run < cols && current[r][j + run] == v) {
                    ++run;
                }

                if (k < cols) {
                    encoded[r][k++] = (run > 255) ? 255 : run;
                }
                if (k < cols) {
                    encoded[r][k++] = v;
                }

                j += run;
            }

            int rem = cols - k;
            int *dst = &encoded[r][k];
            while (rem > 0) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)rem);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(dst, vz, vl);
                dst += (int)vl;
                rem -= (int)vl;
            }
        }

        for (int br = 0; br < rows; br += 2) {
            int has_r1 = (br + 1 < rows);

            for (int bc = 0; bc < cols; bc += 2) {
                int has_c1 = (bc + 1 < cols);
                int sum = 0;
                int cnt = 0;

                sum += encoded[br][bc];
                ++cnt;
                if (has_c1) {
                    sum += encoded[br][bc + 1];
                    ++cnt;
                }
                if (has_r1) {
                    sum += encoded[br + 1][bc];
                    ++cnt;
                    if (has_c1) {
                        sum += encoded[br + 1][bc + 1];
                        ++cnt;
                    }
                }

                int avg = cnt ? (sum / cnt) : 0;

                if (has_c1) {
                    unsigned long vl = vl2_e32m1;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1(&encoded[br][bc], vl);
                    v0 = __riscv_vadd_vx_i32m1(v0, avg, vl);
                    v0 = __riscv_vsra_vx_i32m1(v0, 1, vl);
                    __riscv_vse32_v_i32m1(&current[br][bc], v0, vl);

                    if (has_r1) {
                        vint32m1_t v1 = __riscv_vle32_v_i32m1(&encoded[br + 1][bc], vl);
                        v1 = __riscv_vadd_vx_i32m1(v1, avg, vl);
                        v1 = __riscv_vsra_vx_i32m1(v1, 1, vl);
                        __riscv_vse32_v_i32m1(&current[br + 1][bc], v1, vl);
                    }
                } else {
                    current[br][bc] = (encoded[br][bc] + avg) / 2;
                    if (has_r1) {
                        current[br + 1][bc] = (encoded[br + 1][bc] + avg) / 2;
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = (unsigned char)current[r][c];
        }
    }
}
