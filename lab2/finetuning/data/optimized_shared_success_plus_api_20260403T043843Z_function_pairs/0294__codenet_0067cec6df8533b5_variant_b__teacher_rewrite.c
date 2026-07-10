/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0294
 * Dataset record id: teacher::codenet_0067cec6df8533b5_variant_b::grounded_direct_v1
 * sample_id: codenet_0067cec6df8533b5_variant_b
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
int prime_stride_block_accumulate(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride, unsigned char *vis, int vis_len) {
    if (!src || !dst || !vis || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols || vis_len < 2) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            drow[c] = 0;
        }
    }

    int n = rows < cols ? rows : cols;
    if (n > vis_len - 1) {
        n = vis_len - 1;
    }
    if (n < 2) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        vis[i] = 0;
    }

    int m = 0;
    while ((m + 1) <= n / (m + 1)) {
        ++m;
    }

    for (int i = 2; i <= m; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= n; j += i) {
                vis[j] = 1;
            }
        }
    }

    int prime_count = 0;
    for (int p = 2; p <= n; ++p) {
        if (vis[p]) {
            continue;
        }
        ++prime_count;

        for (int br = 0; br < rows; br += p) {
            int r_end = br + p;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += p) {
                int c_end = bc + p;
                if (c_end > cols) {
                    c_end = cols;
                }

                long long block_sum = 0;
                int area = (r_end - br) * (c_end - bc);

                for (int r = br; r < r_end; ++r) {
                    const int *srow = src + r * src_stride;
                    for (int c = bc; c < c_end; ++c) {
                        block_sum += srow[c];
                    }
                }

                int block_avg = (int)(block_sum / area);

                for (int r = br; r < r_end; ++r) {
                    int *drow = dst + r * dst_stride;
                    for (int c = bc; c < c_end; ++c) {
                        drow[c] += block_avg;
                    }
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_block_accumulate(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, unsigned char *vis, int vis_len)
{
    if (!src || !dst || !vis || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols || vis_len < 2) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vzero, vl);
            c += (int)vl;
        }
    }

    int n = rows < cols ? rows : cols;
    if (n > vis_len - 1) {
        n = vis_len - 1;
    }
    if (n < 2) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        vis[i] = 0;
    }

    int m = 0;
    while ((m + 1) <= n / (m + 1)) {
        ++m;
    }

    for (int i = 2; i <= m; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= n; j += i) {
                vis[j] = 1;
            }
        }
    }

    int prime_count = 0;
    for (int p = 2; p <= n; ++p) {
        if (vis[p]) {
            continue;
        }
        ++prime_count;

        for (int br = 0; br < rows; br += p) {
            int r_end = br + p;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += p) {
                int c_end = bc + p;
                if (c_end > cols) {
                    c_end = cols;
                }

                long long block_sum = 0;
                int area = (r_end - br) * (c_end - bc);

                for (int r = br; r < r_end; ++r) {
                    const int *srow = src + r * src_stride;
                    for (int c = bc; c < c_end; ++c) {
                        block_sum += srow[c];
                    }
                }

                int block_avg = (int)(block_sum / area);

                for (int r = br; r < r_end; ++r) {
                    int *drow = dst + r * dst_stride;
                    int c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                        vint32m1_t vdst = __riscv_vle32_v_i32m1(drow + c, vl);
                        vdst = __riscv_vadd_vx_i32m1(vdst, block_avg, vl);
                        __riscv_vse32_v_i32m1(drow + c, vdst, vl);
                        c += (int)vl;
                    }
                }
            }
        }
    }

    return prime_count;
}
