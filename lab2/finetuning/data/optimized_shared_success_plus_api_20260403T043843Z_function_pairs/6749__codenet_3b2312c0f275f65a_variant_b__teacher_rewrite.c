/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6749
 * Dataset record id: teacher::codenet_3b2312c0f275f65a_variant_b::grounded_direct_v1
 * sample_id: codenet_3b2312c0f275f65a_variant_b
 * split: val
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
int compute_digit_match_heatmap(const int secret[4], const int guess[4], int pair_grid[10][10], int neighborhood[10][10]) {
    int i, j, d;
    int hits = 0;
    int blows = 0;
    int freq_secret[10];
    int freq_guess[10];

    for (d = 0; d < 10; ++d) {
        freq_secret[d] = 0;
        freq_guess[d] = 0;
    }

    for (i = 0; i < 10; ++i) {
        for (j = 0; j < 10; ++j) {
            pair_grid[i][j] = 0;
            neighborhood[i][j] = 0;
        }
    }

    for (i = 0; i < 4; ++i) {
        int s = secret[i];
        int g = guess[i];

        if ((unsigned)s < 10u) {
            freq_secret[s] += 1;
        }
        if ((unsigned)g < 10u) {
            freq_guess[g] += 1;
        }

        if ((unsigned)s < 10u && (unsigned)g < 10u) {
            pair_grid[s][g] += (s == g) ? 4 : 1;
        }

        if (s == g) {
            ++hits;
        }

        if (i + 1 < 4) {
            int sn = secret[i + 1];
            int gn = guess[i + 1];
            if ((unsigned)s < 10u && (unsigned)gn < 10u) {
                pair_grid[s][gn] += 2;
            }
            if ((unsigned)sn < 10u && (unsigned)g < 10u) {
                pair_grid[sn][g] += 2;
            }
        }
    }

    for (d = 0; d < 10; ++d) {
        blows += (freq_secret[d] < freq_guess[d]) ? freq_secret[d] : freq_guess[d];
    }
    blows -= hits;
    if (blows < 0) {
        blows = 0;
    }

    for (i = 0; i < 10; ++i) {
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i < 9) ? (i + 1) : i;
        for (j = 0; j < 10; ++j) {
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j < 9) ? (j + 1) : j;
            int r, c;
            int acc = 0;
            for (r = r0; r <= r1; ++r) {
                for (c = c0; c <= c1; ++c) {
                    acc += pair_grid[r][c];
                }
            }
            neighborhood[i][j] = acc;
        }
    }

    for (i = 0; i < 10; i += 2) {
        for (j = 0; j < 10; j += 2) {
            int r, c;
            int block_sum = 0;
            for (r = i; r < i + 2 && r < 10; ++r) {
                for (c = j; c < j + 2 && c < 10; ++c) {
                    block_sum += pair_grid[r][c];
                }
            }
            neighborhood[i][j] += block_sum;
        }
    }

    return hits * 100 + blows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_digit_match_heatmap(const int secret[4], const int guess[4], int pair_grid[10][10], int neighborhood[10][10])
{
    int i, j, d;
    int hits = 0;
    int blows = 0;
    int freq_secret[10];
    int freq_guess[10];

    for (d = 0; d < 10; ++d) {
        freq_secret[d] = 0;
        freq_guess[d] = 0;
    }

    {
        int32_t *pg = (int32_t *)&pair_grid[0][0];
        int32_t *nb = (int32_t *)&neighborhood[0][0];
        size_t n = 100;
        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);

        size_t idx = 0;
        for (; idx + vl <= n; idx += vl) {
            __riscv_vse32_v_i32m1(pg + idx, v0, vl);
            __riscv_vse32_v_i32m1(nb + idx, v0, vl);
        }
        if (idx < n) {
            size_t vlt = __riscv_vsetvl_e32m1(n - idx);
            vint32m1_t v0t = __riscv_vmv_v_x_i32m1(0, vlt);
            __riscv_vse32_v_i32m1(pg + idx, v0t, vlt);
            __riscv_vse32_v_i32m1(nb + idx, v0t, vlt);
        }
    }

    for (i = 0; i < 4; ++i) {
        int s = secret[i];
        int g = guess[i];

        if ((unsigned)s < 10u) {
            freq_secret[s] += 1;
        }
        if ((unsigned)g < 10u) {
            freq_guess[g] += 1;
        }

        if ((unsigned)s < 10u && (unsigned)g < 10u) {
            pair_grid[s][g] += (s == g) ? 4 : 1;
        }

        if (s == g) {
            ++hits;
        }

        if (i + 1 < 4) {
            int sn = secret[i + 1];
            int gn = guess[i + 1];
            if ((unsigned)s < 10u && (unsigned)gn < 10u) {
                pair_grid[s][gn] += 2;
            }
            if ((unsigned)sn < 10u && (unsigned)g < 10u) {
                pair_grid[sn][g] += 2;
            }
        }
    }

    for (d = 0; d < 10; ++d) {
        int a = freq_secret[d];
        int b = freq_guess[d];
        blows += (a < b) ? a : b;
    }
    blows -= hits;
    if (blows < 0) {
        blows = 0;
    }

    for (i = 0; i < 10; ++i) {
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i < 9) ? (i + 1) : i;

        {
            int acc0 = 0;
            int r, c;
            for (r = r0; r <= r1; ++r) {
                for (c = 0; c <= 1; ++c) {
                    acc0 += pair_grid[r][c];
                }
            }
            neighborhood[i][0] = acc0;
        }

        j = 1;
        while (j < 9) {
            size_t avl = (size_t)(9 - j);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            int r;
            for (r = r0; r <= r1; ++r) {
                const int32_t *row = (const int32_t *)&pair_grid[r][0];
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (j - 1), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(row + j, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row + (j + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&neighborhood[i][j], vacc, vl);
            j += (int)vl;
        }

        {
            int acc9 = 0;
            int r, c;
            for (r = r0; r <= r1; ++r) {
                for (c = 8; c <= 9; ++c) {
                    acc9 += pair_grid[r][c];
                }
            }
            neighborhood[i][9] = acc9;
        }
    }

    for (i = 0; i < 10; i += 2) {
        for (j = 0; j < 10; j += 2) {
            int r, c;
            int block_sum = 0;
            for (r = i; r < i + 2 && r < 10; ++r) {
                for (c = j; c < j + 2 && c < 10; ++c) {
                    block_sum += pair_grid[r][c];
                }
            }
            neighborhood[i][j] += block_sum;
        }
    }

    return hits * 100 + blows;
}
