/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1388
 * Dataset record id: teacher::codenet_31add1ce8e5ea48f_variant_b::grounded_direct_v1
 * sample_id: codenet_31add1ce8e5ea48f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int merge_path_feature_block(
    int n,
    int log_n,
    const int up[n][log_n],
    const int depth[n],
    const float values[n][8],
    int x,
    int y,
    float block_out[3][8]
) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 8; ++c) {
            block_out[r][c] = 0.0f;
        }
    }

    if (n <= 0 || log_n <= 0) {
        return -1;
    }
    if (x < 0 || x >= n || y < 0 || y >= n) {
        return -1;
    }

    if (depth[x] < depth[y]) {
        int tmp = x;
        x = y;
        y = tmp;
    }

    int gap = depth[x] - depth[y];
    for (int k = 0; k < log_n; ++k) {
        if ((gap >> k) & 1) {
            x = up[x][k];
            if (x < 0 || x >= n) {
                return -1;
            }
        }
    }

    int meet = -1;
    if (x == y) {
        meet = x;
    } else {
        for (int k = log_n - 1; k >= 0; --k) {
            int nx = up[x][k];
            int ny = up[y][k];
            if (nx >= 0 && nx < n && ny >= 0 && ny < n && nx != ny) {
                x = nx;
                y = ny;
            }
        }
        meet = up[x][0];
        if (meet < 0 || meet >= n) {
            return -1;
        }
    }

    int cur = meet;
    for (int row = 0; row < 3; ++row) {
        if (cur < 0 || cur >= n) {
            break;
        }

        int left = cur - 1;
        int right = cur + 1;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        for (int col = 0; col < 8; ++col) {
            float acc = 0.0f;
            for (int p = left; p <= right; ++p) {
                acc += values[p][col];
            }
            block_out[row][col] = acc / (float)(right - left + 1);
        }

        cur = up[cur][0];
    }

    return meet;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_path_feature_block(int n, int log_n, const int up[n][log_n], const int depth[n], const float values[n][8], int x, int y, float block_out[3][8])
{
    for (int r = 0; r < 3; ++r) {
        int c = 0;
        while (c < 8) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - c));
            vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(&block_out[r][c], z, vl);
            c += (int)vl;
        }
    }

    if (n <= 0 || log_n <= 0) {
        return -1;
    }
    if (x < 0 || x >= n || y < 0 || y >= n) {
        return -1;
    }

    if (depth[x] < depth[y]) {
        int tmp = x;
        x = y;
        y = tmp;
    }

    int gap = depth[x] - depth[y];
    for (int k = 0; k < log_n; ++k) {
        if ((gap >> k) & 1) {
            x = up[x][k];
            if (x < 0 || x >= n) {
                return -1;
            }
        }
    }

    int meet = -1;
    if (x == y) {
        meet = x;
    } else {
        for (int k = log_n - 1; k >= 0; --k) {
            int nx = up[x][k];
            int ny = up[y][k];
            if (nx >= 0 && nx < n && ny >= 0 && ny < n && nx != ny) {
                x = nx;
                y = ny;
            }
        }
        meet = up[x][0];
        if (meet < 0 || meet >= n) {
            return -1;
        }
    }

    int cur = meet;
    for (int row = 0; row < 3; ++row) {
        if (cur < 0 || cur >= n) {
            break;
        }

        int left = cur - 1;
        int right = cur + 1;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int count = right - left + 1;
        float inv = 1.0f / (float)count;

        int col = 0;
        while (col < 8) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - col));

            const float *base0 = &values[left][col];
            vfloat32m1_t vacc = __riscv_vle32_v_f32m1(base0, vl);

            for (int p = left + 1; p <= right; ++p) {
                const float *basep = &values[p][col];
                vfloat32m1_t v = __riscv_vle32_v_f32m1(basep, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
            }

            vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vacc, inv, vl);
            __riscv_vse32_v_f32m1(&block_out[row][col], vout, vl);

            col += (int)vl;
        }

        cur = up[cur][0];
    }

    return meet;
}
