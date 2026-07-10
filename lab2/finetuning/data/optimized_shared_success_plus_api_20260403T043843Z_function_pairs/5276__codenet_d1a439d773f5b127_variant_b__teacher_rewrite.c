/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5276
 * Dataset record id: teacher::codenet_d1a439d773f5b127_variant_b::grounded_direct_v1
 * sample_id: codenet_d1a439d773f5b127_variant_b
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
int compute_block_neighbor_spf(const int *grid, int rows, int cols, int limit,
                               int *min_prime, int *prime_list, int *out) {
    int n, j;
    int prime_count = 0;

    if (!grid || !min_prime || !prime_list || !out || rows <= 0 || cols <= 0 || limit < 2) {
        return 0;
    }

    for (n = 0; n <= limit; ++n) {
        min_prime[n] = 0;
    }

    for (n = 2; n <= limit; ++n) {
        if (min_prime[n] == 0) {
            min_prime[n] = n;
            prime_list[prime_count++] = n;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = prime_list[j];
            long long composite = (long long)n * (long long)p;
            if (composite > limit || p > min_prime[n]) {
                break;
            }
            min_prime[(int)composite] = p;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_stop = br + 2;
        if (r_stop > rows) {
            r_stop = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_stop = bc + 2;
            if (c_stop > cols) {
                c_stop = cols;
            }

            for (int r = br; r < r_stop; ++r) {
                for (int c = bc; c < c_stop; ++c) {
                    int sum = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            int idx, v, contrib;

                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            idx = nr * cols + nc;
                            v = grid[idx];
                            if (v < 0) {
                                v = -v;
                            }

                            if (v < 2) {
                                contrib = 1;
                            } else {
                                if (v > limit) {
                                    v = 2 + (v - 2) % (limit - 1);
                                }
                                contrib = min_prime[v];
                            }

                            if (nr == r && nc == c) {
                                sum += contrib * 2;
                            } else {
                                sum += contrib;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_neighbor_spf(const int *grid, int rows, int cols, int limit, int *min_prime, int *prime_list, int *out)
{
    int n, j;
    int prime_count = 0;

    if (!grid || !min_prime || !prime_list || !out || rows <= 0 || cols <= 0 || limit < 2) {
        return 0;
    }

    {
        int i = 0;
        while (i <= limit) {
            size_t avl = (size_t)(limit - i);
            avl += 1;
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(min_prime + i, vzero, vl);
            i += (int)vl;
        }
    }

    for (n = 2; n <= limit; ++n) {
        if (min_prime[n] == 0) {
            min_prime[n] = n;
            prime_list[prime_count++] = n;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = prime_list[j];
            long long composite = (long long)n * (long long)p;
            if (composite > limit || p > min_prime[n]) {
                break;
            }
            min_prime[(int)composite] = p;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        int v, contrib;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        v = grid[nr * cols + nc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (v < 2) {
                            contrib = 1;
                        } else {
                            if (v > limit) {
                                v = 2 + (v - 2) % (limit - 1);
                            }
                            contrib = min_prime[v];
                        }
                        if (nr == r && nc == c) {
                            sum += contrib * 2;
                        } else {
                            sum += contrib;
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return prime_count;
    }

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        int r = 0;
        for (int nr = r - 1; nr <= r + 1; ++nr) {
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                int v, contrib;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                v = grid[nr * cols + nc];
                if (v < 0) {
                    v = -v;
                }
                if (v < 2) {
                    contrib = 1;
                } else {
                    if (v > limit) {
                        v = 2 + (v - 2) % (limit - 1);
                    }
                    contrib = min_prime[v];
                }
                if (nr == r && nc == c) {
                    sum += contrib * 2;
                } else {
                    sum += contrib;
                }
            }
        }
        out[c] = sum;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    int v, contrib;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    v = grid[nr * cols + nc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v < 2) {
                        contrib = 1;
                    } else {
                        if (v > limit) {
                            v = 2 + (v - 2) % (limit - 1);
                        }
                        contrib = min_prime[v];
                    }
                    if (nr == r && nc == c) {
                        sum += contrib * 2;
                    } else {
                        sum += contrib;
                    }
                }
            }
            out[r * cols + c] = sum;
        }

        {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                int limit_minus1 = limit - 1;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    for (int dc = -1; dc <= 1; ++dc) {
                        const int *base = grid + nr * cols + c + dc;
                        vint32m1_t vraw = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vraw, 0, vl);
                        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vraw, vneg, vl);

                        vbool32_t mlt2 = __riscv_vmslt_vx_i32m1_b32(vabs, 2, vl);
                        vbool32_t mgtlim = __riscv_vmsgt_vx_i32m1_b32(vabs, limit, vl);

                        vint32m1_t vminus2 = __riscv_vsub_vx_i32m1(vabs, 2, vl);
                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vminus2, limit_minus1, vl);
                        vint32m1_t vclamp = __riscv_vadd_vx_i32m1(vrem, 2, vl);
                        vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vabs, vclamp, mgtlim, vl);

                        vuint32m1_t vval_u = __riscv_vreinterpret_v_i32m1_u32m1(vval);
                        vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vval_u, 2, vl);
                        vint32m1_t vprime = __riscv_vluxei32_v_i32m1(min_prime, vidx_bytes, vl);
                        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vprime, vone, mlt2, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
                        if (dr == 0 && dc == 0) {
                            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
                        }
                    }
                }

                __riscv_vse32_v_i32m1(out + r * cols + c, vsum, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    int v, contrib;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    v = grid[nr * cols + nc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v < 2) {
                        contrib = 1;
                    } else {
                        if (v > limit) {
                            v = 2 + (v - 2) % (limit - 1);
                        }
                        contrib = min_prime[v];
                    }
                    if (nr == r && nc == c) {
                        sum += contrib * 2;
                    } else {
                        sum += contrib;
                    }
                }
            }
            out[r * cols + c] = sum;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        int r = rows - 1;
        for (int nr = r - 1; nr <= r + 1; ++nr) {
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                int v, contrib;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                v = grid[nr * cols + nc];
                if (v < 0) {
                    v = -v;
                }
                if (v < 2) {
                    contrib = 1;
                } else {
                    if (v > limit) {
                        v = 2 + (v - 2) % (limit - 1);
                    }
                    contrib = min_prime[v];
                }
                if (nr == r && nc == c) {
                    sum += contrib * 2;
                } else {
                    sum += contrib;
                }
            }
        }
        out[r * cols + c] = sum;
    }

    return prime_count;
}
