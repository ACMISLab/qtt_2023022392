/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2790
 * Dataset record id: teacher::codenet_66c145c529d6e9c1_variant_b::grounded_direct_v1
 * sample_id: codenet_66c145c529d6e9c1_variant_b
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
void accumulate_tile_neighborhood(int rows, int cols, int block_size, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            int block_count = 0;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    block_sum += src[r][c];
                    ++block_count;
                }
            }
            int block_avg = block_count > 0 ? (int)(block_sum / block_count) : 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            if (nr == r && nc == c) {
                                continue;
                            }
                            neighbor_sum += src[nr][nc];
                            ++neighbor_count;
                        }
                    }

                    int mixed = src[r][c] * 2 + block_avg;
                    if (neighbor_count > 0) {
                        mixed += (int)(neighbor_sum / neighbor_count);
                    }
                    dst[r][c] = mixed;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_tile_neighborhood(int rows, int cols, int block_size, const int src[rows][cols],
                                  int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    const int has_interior = (rows > 2 && cols > 2);

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            int block_count = 0;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    block_sum += src[r][c];
                    ++block_count;
                }
            }
            int block_avg = block_count > 0 ? (int)(block_sum / block_count) : 0;

            for (int r = br; r < r_end; ++r) {
                int c = bc;

                if (!has_interior || r == 0 || r == rows - 1) {
                    for (; c < c_end; ++c) {
                        long long neighbor_sum = 0;
                        int neighbor_count = 0;

                        for (int nr = r - 1; nr <= r + 1; ++nr) {
                            if ((unsigned)nr >= (unsigned)rows) {
                                continue;
                            }
                            for (int nc = c - 1; nc <= c + 1; ++nc) {
                                if ((unsigned)nc >= (unsigned)cols) {
                                    continue;
                                }
                                if (nr == r && nc == c) {
                                    continue;
                                }
                                neighbor_sum += src[nr][nc];
                                ++neighbor_count;
                            }
                        }

                        int mixed = src[r][c] * 2 + block_avg;
                        if (neighbor_count > 0) {
                            mixed += (int)(neighbor_sum / neighbor_count);
                        }
                        dst[r][c] = mixed;
                    }
                    continue;
                }

                while (c < c_end && c == 0) {
                    long long neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if ((unsigned)nr >= (unsigned)rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if ((unsigned)nc >= (unsigned)cols) {
                                continue;
                            }
                            if (nr == r && nc == c) {
                                continue;
                            }
                            neighbor_sum += src[nr][nc];
                            ++neighbor_count;
                        }
                    }

                    int mixed = src[r][c] * 2 + block_avg;
                    if (neighbor_count > 0) {
                        mixed += (int)(neighbor_sum / neighbor_count);
                    }
                    dst[r][c] = mixed;
                    ++c;
                }

                int vec_end = c_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    const int32_t *center_ptr = (const int32_t *)&src[r][c];
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(center_ptr, vl);
                    vint32m1_t vout = __riscv_vmul_vx_i32m1(vcenter, 2, vl);
                    vout = __riscv_vadd_vx_i32m1(vout, block_avg, vl);

                    const int32_t *rm1 = (const int32_t *)&src[r - 1][c - 1];
                    const int32_t *r0 = (const int32_t *)&src[r][c - 1];
                    const int32_t *rp1 = (const int32_t *)&src[r + 1][c - 1];

                    vint32m1_t n0 = __riscv_vle32_v_i32m1(rm1, vl);
                    vint32m1_t n1 = __riscv_vle32_v_i32m1(rm1 + 1, vl);
                    vint32m1_t n2 = __riscv_vle32_v_i32m1(rm1 + 2, vl);
                    vint32m1_t n3 = __riscv_vle32_v_i32m1(r0, vl);
                    vint32m1_t n4 = __riscv_vle32_v_i32m1(r0 + 2, vl);
                    vint32m1_t n5 = __riscv_vle32_v_i32m1(rp1, vl);
                    vint32m1_t n6 = __riscv_vle32_v_i32m1(rp1 + 1, vl);
                    vint32m1_t n7 = __riscv_vle32_v_i32m1(rp1 + 2, vl);

                    vint64m2_t sum = __riscv_vsext_vf2_i64m2(n0, vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n1, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n2, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n3, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n4, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n5, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n6, vl), vl);
                    sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(n7, vl), vl);

                    vint64m2_t navg = __riscv_vdiv_vx_i64m2(sum, 8, vl);
                    vint32m1_t navg32 = __riscv_vnsra_wx_i32m1(navg, 0, vl);
                    vout = __riscv_vadd_vv_i32m1(vout, navg32, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vout, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    long long neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if ((unsigned)nr >= (unsigned)rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if ((unsigned)nc >= (unsigned)cols) {
                                continue;
                            }
                            if (nr == r && nc == c) {
                                continue;
                            }
                            neighbor_sum += src[nr][nc];
                            ++neighbor_count;
                        }
                    }

                    int mixed = src[r][c] * 2 + block_avg;
                    if (neighbor_count > 0) {
                        mixed += (int)(neighbor_sum / neighbor_count);
                    }
                    dst[r][c] = mixed;
                }
            }
        }
    }
}
