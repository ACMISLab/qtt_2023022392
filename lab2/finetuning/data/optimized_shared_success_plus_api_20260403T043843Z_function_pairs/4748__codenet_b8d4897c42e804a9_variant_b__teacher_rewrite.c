/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4748
 * Dataset record id: teacher::codenet_b8d4897c42e804a9_variant_b::grounded_direct_v1
 * sample_id: codenet_b8d4897c42e804a9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
int topo_block_neighborhood_fuse(int n, int m, const int *adj_matrix, const float *input, float *output, int *order_out)
{
    if (n <= 0 || m <= 0 || adj_matrix == 0 || input == 0 || output == 0 || order_out == 0) {
        return 0;
    }

    int indeg[n];
    int queue[n];
    int head = 0;
    int tail = 0;
    int i, j, k;

    for (i = 0; i < n; ++i) {
        indeg[i] = 0;
        for (j = 0; j < n; ++j) {
            if (adj_matrix[j * n + i] != 0) {
                ++indeg[i];
            }
        }
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < m; ++j) {
            output[i * m + j] = input[i * m + j];
        }
        if (indeg[i] == 0) {
            queue[tail++] = i;
        }
    }

    int count = 0;
    while (head < tail) {
        int v = queue[head++];
        order_out[count++] = v;

        for (j = 0; j < n; ++j) {
            if (adj_matrix[v * n + j] == 0) {
                continue;
            }

            for (k = 0; k < m; ++k) {
                output[j * m + k] += 0.25f * output[v * m + k];
            }

            --indeg[j];
            if (indeg[j] == 0) {
                queue[tail++] = j;
            }
        }
    }

    if (count != n) {
        return 0;
    }

    float smooth[n * m];
    for (i = 0; i < n * m; ++i) {
        smooth[i] = 0.0f;
    }

    const int block = 8;
    for (int bi = 0; bi < n; bi += block) {
        int i_end = bi + block;
        if (i_end > n) {
            i_end = n;
        }

        for (int bj = 0; bj < m; bj += block) {
            int j_end = bj + block;
            if (j_end > m) {
                j_end = m;
            }

            for (i = bi; i < i_end; ++i) {
                for (j = bj; j < j_end; ++j) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= n) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= m) {
                                continue;
                            }
                            sum += output[ni * m + nj];
                            ++cnt;
                        }
                    }

                    smooth[i * m + j] = sum / (float)cnt;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < m; ++j) {
            output[i * m + j] = 0.6f * output[i * m + j] + 0.4f * smooth[i * m + j];
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int topo_block_neighborhood_fuse(int n, int m, const int *adj_matrix, const float *input, float *output, int *order_out)
{
    if (n <= 0 || m <= 0 || adj_matrix == 0 || input == 0 || output == 0 || order_out == 0) {
        return 0;
    }

    int indeg[n];
    int queue[n];
    int head = 0;
    int tail = 0;
    int i, j, k;

    for (i = 0; i < n; ++i) {
        indeg[i] = 0;
        for (j = 0; j < n; ++j) {
            if (adj_matrix[j * n + i] != 0) {
                ++indeg[i];
            }
        }
    }

    for (i = 0; i < n; ++i) {
        int base = i * m;
        for (k = 0; k < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - k));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + base + k, vl);
            __riscv_vse32_v_f32m1(output + base + k, vin, vl);
            k += (int)vl;
        }
        if (indeg[i] == 0) {
            queue[tail++] = i;
        }
    }

    int count = 0;
    while (head < tail) {
        int v = queue[head++];
        order_out[count++] = v;

        for (j = 0; j < n; ++j) {
            if (adj_matrix[v * n + j] == 0) {
                continue;
            }

            float *dst = output + j * m;
            const float *src = output + v * m;
            for (k = 0; k < m; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - k));
                vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + k, vl);
                vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + k, vl);
                vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vdst, 0.25f, vsrc, vl);
                __riscv_vse32_v_f32m1(dst + k, vout, vl);
                k += (int)vl;
            }

            --indeg[j];
            if (indeg[j] == 0) {
                queue[tail++] = j;
            }
        }
    }

    if (count != n) {
        return 0;
    }

    float smooth[n * m];

    const int block = 8;
    for (int bi = 0; bi < n; bi += block) {
        int i_end = bi + block;
        if (i_end > n) {
            i_end = n;
        }

        for (int bj = 0; bj < m; bj += block) {
            int j_end = bj + block;
            if (j_end > m) {
                j_end = m;
            }

            for (i = bi; i < i_end; ++i) {
                for (j = bj; j < j_end; ++j) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= n) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= m) {
                                continue;
                            }
                            sum += output[ni * m + nj];
                            ++cnt;
                        }
                    }

                    smooth[i * m + j] = sum / (float)cnt;
                }
            }
        }
    }

    int total = n * m;
    for (k = 0; k < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));
        vfloat32m1_t vout = __riscv_vle32_v_f32m1(output + k, vl);
        vfloat32m1_t vsm = __riscv_vle32_v_f32m1(smooth + k, vl);
        vfloat32m1_t vmix = __riscv_vfmul_vf_f32m1(vout, 0.6f, vl);
        vmix = __riscv_vfmacc_vf_f32m1(vmix, 0.4f, vsm, vl);
        __riscv_vse32_v_f32m1(output + k, vmix, vl);
        k += (int)vl;
    }

    return 1;
}
