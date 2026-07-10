/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0487
 * Dataset record id: teacher::codenet_0df1f5b2dc06497c_variant_b::grounded_direct_v1
 * sample_id: codenet_0df1f5b2dc06497c_variant_b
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
int neighborhood_overlap_score(int rows, int cols, const int a[rows][cols], const int b[rows][cols]) {
    int score = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int hit = 0;
            for (int di = -1; di <= 1 && !hit; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                        continue;
                    }
                    if (a[i][j] == b[ni][nj]) {
                        hit = 1;
                        break;
                    }
                }
            }
            score += hit;
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_overlap_score(int rows, int cols, const int a[rows][cols], const int b[rows][cols])
{
    int score = 0;

    for (int i = 0; i < rows; ++i) {
        if (i == 0 || i == rows - 1 || cols < 3) {
            for (int j = 0; j < cols; ++j) {
                int hit = 0;
                for (int di = -1; di <= 1 && !hit; ++di) {
                    int ni = i + di;
                    if ((unsigned)ni >= (unsigned)rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if ((di == 0 && dj == 0) || (unsigned)nj >= (unsigned)cols) {
                            continue;
                        }
                        if (a[i][j] == b[ni][nj]) {
                            hit = 1;
                            break;
                        }
                    }
                }
                score += hit;
            }
            continue;
        }

        {
            int j = 0;
            int hit = 0;
            for (int di = -1; di <= 1 && !hit; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || (unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    if (a[i][j] == b[ni][nj]) {
                        hit = 1;
                        break;
                    }
                }
            }
            score += hit;
        }

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t va = __riscv_vle32_v_i32m1(&a[i][j], vl);
            vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);

            vbool32_t m;

            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i - 1][j - 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);
            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i - 1][j], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);
            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i - 1][j + 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);

            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i][j - 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);
            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i][j + 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);

            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i + 1][j - 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);
            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i + 1][j], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);
            m = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(&b[i + 1][j + 1], vl), vl);
            vhit = __riscv_vmerge_vvm_i32m1(vhit, vones, m, vl);

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vhit, vacc, vl);
            int32_t part;
            __riscv_vse32_v_i32m1(&part, vsum, 1);
            score += (int)part;

            j += (int)vl;
        }

        {
            int j_right = cols - 1;
            int hit = 0;
            for (int di = -1; di <= 1 && !hit; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j_right + dj;
                    if ((di == 0 && dj == 0) || (unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    if (a[i][j_right] == b[ni][nj]) {
                        hit = 1;
                        break;
                    }
                }
            }
            score += hit;
        }
    }

    return score;
}
