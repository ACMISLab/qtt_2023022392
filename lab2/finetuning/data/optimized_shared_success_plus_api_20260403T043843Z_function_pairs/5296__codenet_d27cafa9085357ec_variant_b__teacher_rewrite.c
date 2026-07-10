/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5296
 * Dataset record id: teacher::codenet_d27cafa9085357ec_variant_b::grounded_direct_v1
 * sample_id: codenet_d27cafa9085357ec_variant_b
 * split: train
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
int max_block_component_sum(const int *matrix, int rows, int cols, int *parent, int *rankv, int *region_sum) {
    if (!matrix || !parent || !rankv || !region_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        parent[i] = i;
        rankv[i] = 0;
        region_sum[i] = (matrix[i] > 0) ? matrix[i] : 0;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    if (matrix[idx] <= 0) {
                        continue;
                    }

                    if (r > 0) {
                        int up = (r - 1) * cols + c;
                        if (matrix[up] > 0) {
                            int ra = idx;
                            while (parent[ra] != ra) {
                                ra = parent[ra];
                            }
                            int x = idx;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = ra;
                                x = nx;
                            }

                            int rb = up;
                            while (parent[rb] != rb) {
                                rb = parent[rb];
                            }
                            x = up;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = rb;
                                x = nx;
                            }

                            if (ra != rb) {
                                if (rankv[ra] < rankv[rb]) {
                                    parent[ra] = rb;
                                    region_sum[rb] += region_sum[ra];
                                } else if (rankv[ra] > rankv[rb]) {
                                    parent[rb] = ra;
                                    region_sum[ra] += region_sum[rb];
                                } else {
                                    parent[rb] = ra;
                                    rankv[ra] += 1;
                                    region_sum[ra] += region_sum[rb];
                                }
                            }
                        }
                    }

                    if (c > 0) {
                        int left = r * cols + (c - 1);
                        if (matrix[left] > 0) {
                            int ra = idx;
                            while (parent[ra] != ra) {
                                ra = parent[ra];
                            }
                            int x = idx;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = ra;
                                x = nx;
                            }

                            int rb = left;
                            while (parent[rb] != rb) {
                                rb = parent[rb];
                            }
                            x = left;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = rb;
                                x = nx;
                            }

                            if (ra != rb) {
                                if (rankv[ra] < rankv[rb]) {
                                    parent[ra] = rb;
                                    region_sum[rb] += region_sum[ra];
                                } else if (rankv[ra] > rankv[rb]) {
                                    parent[rb] = ra;
                                    region_sum[ra] += region_sum[rb];
                                } else {
                                    parent[rb] = ra;
                                    rankv[ra] += 1;
                                    region_sum[ra] += region_sum[rb];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    int best = 0;
    for (int i = 0; i < total; ++i) {
        if (matrix[i] <= 0) {
            continue;
        }

        int root = i;
        while (parent[root] != root) {
            root = parent[root];
        }

        int x = i;
        while (parent[x] != x) {
            int nx = parent[x];
            parent[x] = root;
            x = nx;
        }

        if (region_sum[root] > best) {
            best = region_sum[root];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_block_component_sum(const int *matrix, int rows, int cols, int *parent, int *rankv, int *region_sum)
{
    if (!matrix || !parent || !rankv || !region_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vuint32m1_t v_id = __riscv_vid_v_u32m1(vl);
        v_id = __riscv_vadd_vx_u32m1(v_id, (uint32_t)i, vl);
        vint32m1_t v_idx = __riscv_vreinterpret_v_u32m1_i32m1(v_id);
        __riscv_vse32_v_i32m1(parent + i, v_idx, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(rankv + i, vzero, vl);

        vint32m1_t vmat = __riscv_vle32_v_i32m1(matrix + i, vl);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vmat, 0, vl);
        __riscv_vse32_v_i32m1(region_sum + i, vpos, vl);

        i += (int)vl;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    if (matrix[idx] <= 0) {
                        continue;
                    }

                    if (r > 0) {
                        int up = (r - 1) * cols + c;
                        if (matrix[up] > 0) {
                            int ra = idx;
                            while (parent[ra] != ra) {
                                ra = parent[ra];
                            }
                            int x = idx;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = ra;
                                x = nx;
                            }

                            int rb = up;
                            while (parent[rb] != rb) {
                                rb = parent[rb];
                            }
                            x = up;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = rb;
                                x = nx;
                            }

                            if (ra != rb) {
                                if (rankv[ra] < rankv[rb]) {
                                    parent[ra] = rb;
                                    region_sum[rb] += region_sum[ra];
                                } else if (rankv[ra] > rankv[rb]) {
                                    parent[rb] = ra;
                                    region_sum[ra] += region_sum[rb];
                                } else {
                                    parent[rb] = ra;
                                    rankv[ra] += 1;
                                    region_sum[ra] += region_sum[rb];
                                }
                            }
                        }
                    }

                    if (c > 0) {
                        int left = r * cols + (c - 1);
                        if (matrix[left] > 0) {
                            int ra = idx;
                            while (parent[ra] != ra) {
                                ra = parent[ra];
                            }
                            int x = idx;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = ra;
                                x = nx;
                            }

                            int rb = left;
                            while (parent[rb] != rb) {
                                rb = parent[rb];
                            }
                            x = left;
                            while (parent[x] != x) {
                                int nx = parent[x];
                                parent[x] = rb;
                                x = nx;
                            }

                            if (ra != rb) {
                                if (rankv[ra] < rankv[rb]) {
                                    parent[ra] = rb;
                                    region_sum[rb] += region_sum[ra];
                                } else if (rankv[ra] > rankv[rb]) {
                                    parent[rb] = ra;
                                    region_sum[ra] += region_sum[rb];
                                } else {
                                    parent[rb] = ra;
                                    rankv[ra] += 1;
                                    region_sum[ra] += region_sum[rb];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    int best = 0;
    for (int j = 0; j < total; ++j) {
        if (matrix[j] <= 0) {
            continue;
        }

        int root = j;
        while (parent[root] != root) {
            root = parent[root];
        }

        int x = j;
        while (parent[x] != x) {
            int nx = parent[x];
            parent[x] = root;
            x = nx;
        }

        if (region_sum[root] > best) {
            best = region_sum[root];
        }
    }

    return best;
}
