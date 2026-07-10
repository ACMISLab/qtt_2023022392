/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1670
 * Dataset record id: teacher::codenet_3b94803d65d9aab2_variant_b::grounded_direct_v1
 * sample_id: codenet_3b94803d65d9aab2_variant_b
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
void tiled_prime_neighbor_count(const int *matrix, int rows, int cols, int limit, unsigned char *prime, int *out) {
    if (rows <= 0 || cols <= 0 || limit < 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    if (limit >= 1) {
        prime[1] = 0;
    }

    for (int p = 2; p * p <= limit; ++p) {
        if (prime[p] == 0) {
            continue;
        }
        for (int x = p * p; x <= limit; x += p) {
            prime[x] = 0;
        }
    }

    const int tile_r = 8;
    const int tile_c = 8;

    for (int br = 0; br < rows; br += tile_r) {
        int r_end = br + tile_r;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_c) {
            int c_end = bc + tile_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int nr0 = (r > 0) ? (r - 1) : r;
                    int nr1 = (r + 1 < rows) ? (r + 1) : r;
                    int nc0 = (c > 0) ? (c - 1) : c;
                    int nc1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int nr = nr0; nr <= nr1; ++nr) {
                        int base = nr * cols;
                        for (int nc = nc0; nc <= nc1; ++nc) {
                            int v = matrix[base + nc];
                            if (v >= 0 && v <= limit && prime[v] != 0) {
                                sum += 1;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_prime_neighbor_count(const int *matrix, int rows, int cols, int limit, unsigned char *prime, int *out) {
    if (rows <= 0 || cols <= 0 || limit < 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    if (limit >= 1) {
        prime[1] = 0;
    }

    for (int p = 2; p * p <= limit; ++p) {
        if (prime[p] == 0) {
            continue;
        }
        for (int x = p * p; x <= limit; x += p) {
            prime[x] = 0;
        }
    }

    const int tile_r = 8;
    const int tile_c = 8;

    for (int br = 0; br < rows; br += tile_r) {
        int r_end = br + tile_r;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_c) {
            int c_end = bc + tile_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int nr0 = (r > 0) ? (r - 1) : r;
                int nr1 = (r + 1 < rows) ? (r + 1) : r;

                int c = bc;
                while (c < c_end) {
                    if (c <= 0 || c >= cols - 1) {
                        int sum = 0;
                        int nc0 = (c > 0) ? (c - 1) : c;
                        int nc1 = (c + 1 < cols) ? (c + 1) : c;
                        for (int nr = nr0; nr <= nr1; ++nr) {
                            int base = nr * cols;
                            for (int nc = nc0; nc <= nc1; ++nc) {
                                int v = matrix[base + nc];
                                if (v >= 0 && v <= limit && prime[v] != 0) {
                                    sum += 1;
                                }
                            }
                        }
                        out[r * cols + c] = sum;
                        ++c;
                        continue;
                    }

                    int avl = c_end - c;
                    int interior = (cols - 1) - c;
                    if (interior < avl) {
                        avl = interior;
                    }
                    if (avl <= 0) {
                        int sum = 0;
                        int nc0 = (c > 0) ? (c - 1) : c;
                        int nc1 = (c + 1 < cols) ? (c + 1) : c;
                        for (int nr = nr0; nr <= nr1; ++nr) {
                            int base = nr * cols;
                            for (int nc = nc0; nc <= nc1; ++nc) {
                                int v = matrix[base + nc];
                                if (v >= 0 && v <= limit && prime[v] != 0) {
                                    sum += 1;
                                }
                            }
                        }
                        out[r * cols + c] = sum;
                        ++c;
                        continue;
                    }

                    size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
                    vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
                    vuint8mf4_t vcnt = __riscv_vmv_v_x_u8mf4(0, vl);

                    for (int nr = nr0; nr <= nr1; ++nr) {
                        const int *row_ptr = matrix + nr * cols + c;

                        vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);

                        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vleft, limit, vl);
                        vint32m1_t vidx_i = __riscv_vmax_vx_i32m1(vleft, 0, vl);
                        vidx_i = __riscv_vmerge_vvm_i32m1(vidx_i, vzero_i, mgt, vl);
                        vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
                        vuint8mf4_t vp =
                            __riscv_vluxei32_v_u8mf4((const uint8_t *)prime, vidx, vl);
                        vcnt = __riscv_vadd_vv_u8mf4(vcnt, vp, vl);

                        mgt = __riscv_vmsgt_vx_i32m1_b32(vmid, limit, vl);
                        vidx_i = __riscv_vmax_vx_i32m1(vmid, 0, vl);
                        vidx_i = __riscv_vmerge_vvm_i32m1(vidx_i, vzero_i, mgt, vl);
                        vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
                        vp = __riscv_vluxei32_v_u8mf4((const uint8_t *)prime, vidx, vl);
                        vcnt = __riscv_vadd_vv_u8mf4(vcnt, vp, vl);

                        mgt = __riscv_vmsgt_vx_i32m1_b32(vright, limit, vl);
                        vidx_i = __riscv_vmax_vx_i32m1(vright, 0, vl);
                        vidx_i = __riscv_vmerge_vvm_i32m1(vidx_i, vzero_i, mgt, vl);
                        vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
                        vp = __riscv_vluxei32_v_u8mf4((const uint8_t *)prime, vidx, vl);
                        vcnt = __riscv_vadd_vv_u8mf4(vcnt, vp, vl);
                    }

                    vuint32m1_t vcnt32 = __riscv_vzext_vf4_u32m1(vcnt, vl);
                    vint32m1_t vcnt_i = __riscv_vreinterpret_v_u32m1_i32m1(vcnt32);
                    __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + c), vcnt_i, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
