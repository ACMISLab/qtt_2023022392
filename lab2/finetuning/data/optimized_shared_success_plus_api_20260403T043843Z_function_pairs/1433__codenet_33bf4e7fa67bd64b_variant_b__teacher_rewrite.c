/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1433
 * Dataset record id: teacher::codenet_33bf4e7fa67bd64b_variant_b::grounded_direct_v1
 * sample_id: codenet_33bf4e7fa67bd64b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int reverse_adjacency_and_shared_incoming(const int *adj, int n, int block_size,
                                          int *rev, int *in_degree, int *shared_in)
{
    if (adj == 0 || rev == 0 || in_degree == 0 || shared_in == 0 || n <= 0) {
        return -1;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    int total = n * n;
    for (int i = 0; i < n; ++i) {
        in_degree[i] = 0;
    }
    for (int i = 0; i < total; ++i) {
        rev[i] = 0;
        shared_in[i] = 0;
    }

    for (int bi = 0; bi < n; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > n) {
            i_end = n;
        }
        for (int bj = 0; bj < n; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > n) {
                j_end = n;
            }
            for (int i = bi; i < i_end; ++i) {
                const int *src_row = adj + i * n;
                int j = bj;
                while (j < j_end) {
                    int edge = src_row[j];
                    if (edge != 0) {
                        rev[j * n + i] = edge;
                        in_degree[j] += 1;
                    }
                    ++j;
                }
            }
        }
    }

    for (int bu = 0; bu < n; bu += block_size) {
        int u_end = bu + block_size;
        if (u_end > n) {
            u_end = n;
        }
        for (int bv = 0; bv < n; bv += block_size) {
            int v_end = bv + block_size;
            if (v_end > n) {
                v_end = n;
            }
            for (int u = bu; u < u_end; ++u) {
                const int *row_u = rev + u * n;
                int *dst_row = shared_in + u * n;
                for (int v = bv; v < v_end; ++v) {
                    const int *row_v = rev + v * n;
                    int common = 0;
                    int bw = 0;
                    while (bw < n) {
                        int w_end = bw + block_size;
                        if (w_end > n) {
                            w_end = n;
                        }
                        for (int w = bw; w < w_end; ++w) {
                            if (row_u[w] != 0 && row_v[w] != 0) {
                                common += 1;
                            }
                        }
                        bw += block_size;
                    }
                    dst_row[v] = common;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_adjacency_and_shared_incoming(const int *adj, int n, int block_size, int *rev, int *in_degree, int *shared_in)
{
    if (adj == 0 || rev == 0 || in_degree == 0 || shared_in == 0 || n <= 0) {
        return -1;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(in_degree + i), vz, vl);
        i += (int)vl;
    }

    int total = n * n;
    if (total > 0) {
        for (int i = 0; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(rev + i), vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(shared_in + i), vz, vl);
            i += (int)vl;
        }
    }

    for (int bi = 0; bi < n; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > n) {
            i_end = n;
        }
        for (int bj = 0; bj < n; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > n) {
                j_end = n;
            }
            for (int i = bi; i < i_end; ++i) {
                const int *src_row = adj + i * n;
                for (int j = bj; j < j_end; ++j) {
                    int edge = src_row[j];
                    if (edge != 0) {
                        rev[j * n + i] = edge;
                        in_degree[j] += 1;
                    }
                }
            }
        }
    }

    for (int bu = 0; bu < n; bu += block_size) {
        int u_end = bu + block_size;
        if (u_end > n) {
            u_end = n;
        }
        for (int bv = 0; bv < n; bv += block_size) {
            int v_end = bv + block_size;
            if (v_end > n) {
                v_end = n;
            }
            for (int u = bu; u < u_end; ++u) {
                const int *row_u = rev + u * n;
                int *dst_row = shared_in + u * n;

                for (int v = bv; v < v_end; ++v) {
                    const int *row_v = rev + v * n;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    int w = 0;
                    while (w < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - w));

                        vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(row_u + w), vl);
                        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(row_v + w), vl);

                        vbool32_t mu = __riscv_vmsne_vx_i32m1_b32(vu, 0, vl);
                        vbool32_t mv = __riscv_vmsne_vx_i32m1_b32(vv, 0, vl);
                        vbool32_t m = __riscv_vmand_mm_b32(mu, mv, vl);

                        acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vl);
                        w += (int)vl;
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(acc, vzero, vlmax);
                    int32_t common = 0;
                    __riscv_vse32_v_i32m1(&common, vsum, 1);
                    dst_row[v] = (int)common;
                }
            }
        }
    }

    return 0;
}
