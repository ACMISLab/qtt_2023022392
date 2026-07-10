/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5331
 * Dataset record id: teacher::codenet_d3e8acab3e5a6549_variant_b::grounded_direct_v1
 * sample_id: codenet_d3e8acab3e5a6549_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_dag_flow_from_matrix(
    int n,
    const float *adj,
    const float *node_value,
    float *accum,
    int *indegree,
    int *queue,
    int *topo_order,
    float *adj_t
) {
    int i, j;

    for (i = 0; i < n; ++i) {
        indegree[i] = 0;
        accum[i] = node_value[i];
    }

    for (i = 0; i < n; i += 16) {
        int i_end = i + 16;
        if (i_end > n) i_end = n;
        for (j = 0; j < n; j += 16) {
            int j_end = j + 16;
            if (j_end > n) j_end = n;
            for (int r = i; r < i_end; ++r) {
                const float *row = adj + r * n;
                for (int c = j; c < j_end; ++c) {
                    float w = row[c];
                    adj_t[c * n + r] = w;
                    if (w != 0.0f) {
                        indegree[c] += 1;
                    }
                }
            }
        }
    }

    int head = 0, tail = 0;
    for (i = 0; i < n; ++i) {
        if (indegree[i] == 0) {
            queue[tail++] = i;
        }
    }

    int count = 0;
    while (head < tail) {
        int u = queue[head++];
        topo_order[count++] = u;
        const float *row = adj + u * n;
        for (j = 0; j < n; ++j) {
            if (row[j] != 0.0f) {
                indegree[j] -= 1;
                if (indegree[j] == 0) {
                    queue[tail++] = j;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (indegree[i] > 0) {
            topo_order[count++] = i;
        }
    }

    for (i = 0; i < count; ++i) {
        int v = topo_order[i];
        float sum = node_value[v];
        const float *incoming = adj_t + v * n;
        for (j = 0; j < n; ++j) {
            float w = incoming[j];
            if (w != 0.0f) {
                sum += w * accum[j];
            }
        }
        accum[v] = sum;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_dag_flow_from_matrix(int n, const float *adj, const float *node_value, float *accum, int *indegree, int *queue, int *topo_order, float *adj_t)
{
    if (n <= 0) {
        return 0;
    }

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v_zero_i32 = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(indegree + i, v_zero_i32, vl);

        vfloat32m8_t v_node = __riscv_vle32_v_f32m8(node_value + i, vl);
        __riscv_vse32_v_f32m8(accum + i, v_node, vl);
        i += (int)vl;
    }

    ptrdiff_t tstride = (ptrdiff_t)n * (ptrdiff_t)sizeof(float);
    for (int r = 0; r < n; ++r) {
        const float *row = adj + (size_t)r * (size_t)n;
        int c = 0;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - c));
            vfloat32m8_t v_w = __riscv_vle32_v_f32m8(row + c, vl);
            __riscv_vsse32_v_f32m8(adj_t + (size_t)c * (size_t)n + (size_t)r, tstride, v_w, vl);

            vbool4_t m_nz = __riscv_vmfne_vf_f32m8_b4(v_w, 0.0f, vl);
            vint32m8_t v_deg = __riscv_vle32_v_i32m8(indegree + c, vl);
            v_deg = __riscv_vadd_vx_i32m8_m(m_nz, v_deg, 1, vl);
            __riscv_vse32_v_i32m8(indegree + c, v_deg, vl);
            c += (int)vl;
        }
    }

    int head = 0, tail = 0;
    for (i = 0; i < n; ++i) {
        if (indegree[i] == 0) {
            queue[tail++] = i;
        }
    }

    int count = 0;
    while (head < tail) {
        int u = queue[head++];
        topo_order[count++] = u;
        const float *row = adj + (size_t)u * (size_t)n;
        for (int j = 0; j < n; ++j) {
            if (row[j] != 0.0f) {
                indegree[j] -= 1;
                if (indegree[j] == 0) {
                    queue[tail++] = j;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (indegree[i] > 0) {
            topo_order[count++] = i;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)n);
    for (i = 0; i < count; ++i) {
        int v = topo_order[i];
        float sum = node_value[v];
        const float *incoming = adj_t + (size_t)v * (size_t)n;

        vfloat32m8_t v_sum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - j));
            vfloat32m8_t v_w = __riscv_vle32_v_f32m8(incoming + j, vl);
            vfloat32m8_t v_a = __riscv_vle32_v_f32m8(accum + j, vl);
            vbool4_t m_nz = __riscv_vmfne_vf_f32m8_b4(v_w, 0.0f, vl);
            vfloat32m8_t v_prod = __riscv_vfmul_vv_f32m8(v_w, v_a, vl);
            v_sum = __riscv_vfadd_vv_f32m8_m(m_nz, v_sum, v_prod, vl);
            j += (int)vl;
        }

        vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t v_red = __riscv_vfredosum_vs_f32m8_f32m1(v_sum, v0, vlmax);
        sum += __riscv_vfmv_f_s_f32m1_f32(v_red);
        accum[v] = sum;
    }

    return count;
}
