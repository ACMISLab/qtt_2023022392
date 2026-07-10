/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5330
 * Dataset record id: teacher::codenet_d3e8acab3e5a6549_variant_a::grounded_direct_v1
 * sample_id: codenet_d3e8acab3e5a6549_variant_a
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
int fuse_topology_stride_reduce(
    int n,
    const unsigned char *adj,
    int adj_stride,
    const float *node_value,
    int scan_stride,
    int *order_out,
    float *score_out,
    int *indegree_buf)
{
    if (n <= 0 || adj == 0 || node_value == 0 || order_out == 0 || score_out == 0 || indegree_buf == 0) {
        return 0;
    }
    if (adj_stride < n) {
        return 0;
    }
    if (scan_stride < 1) {
        scan_stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        indegree_buf[i] = 0;
        score_out[i] = node_value[i];
    }

    for (int src = 0; src < n; ++src) {
        const unsigned char *row = adj + src * adj_stride;
        for (int dst = 0; dst < n; ++dst) {
            if (row[dst] != 0) {
                indegree_buf[dst] += 1;
            }
        }
    }

    int produced = 0;
    for (int pass = 0; pass < n; ++pass) {
        int pick = -1;
        float best = 0.0f;
        int have_pick = 0;

        for (int v = 0; v < n; ++v) {
            if (indegree_buf[v] == 0) {
                if (!have_pick || node_value[v] > best) {
                    best = node_value[v];
                    pick = v;
                    have_pick = 1;
                }
            }
        }

        if (pick < 0) {
            break;
        }

        order_out[produced++] = pick;
        indegree_buf[pick] = -1;

        const unsigned char *row = adj + pick * adj_stride;
        for (int dst = 0; dst < n; ++dst) {
            if (row[dst] != 0 && indegree_buf[dst] > 0) {
                indegree_buf[dst] -= 1;
            }
        }
    }

    for (int pos = produced - 1; pos >= 0; --pos) {
        int v = order_out[pos];
        float incoming = 0.0f;

        for (int offset = 0; offset < scan_stride; ++offset) {
            for (int src = offset; src < n; src += scan_stride) {
                if (adj[src * adj_stride + v] != 0) {
                    float delta = score_out[src] - node_value[v];
                    if (delta > 0.0f) {
                        incoming += 0.25f * delta;
                    }
                }
            }
        }

        if (incoming > 0.0f) {
            score_out[v] += incoming;
        }
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_topology_stride_reduce(int n, const unsigned char *adj, int adj_stride, const float *node_value, int scan_stride, int *order_out, float *score_out, int *indegree_buf)
{
    if (n <= 0 || adj == 0 || node_value == 0 || order_out == 0 || score_out == 0 || indegree_buf == 0) {
        return 0;
    }
    if (adj_stride < n) {
        return 0;
    }
    if (scan_stride < 1) {
        scan_stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        indegree_buf[i] = 0;
    }
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vnode = __riscv_vle32_v_f32m1(node_value + i, vl);
        __riscv_vse32_v_f32m1(score_out + i, vnode, vl);
        i += (int)vl;
    }

    for (int src = 0; src < n; ++src) {
        const unsigned char *row = adj + src * adj_stride;
        for (int dst = 0; dst < n; ++dst) {
            if (row[dst] != 0) {
                indegree_buf[dst] += 1;
            }
        }
    }

    int produced = 0;
    for (int pass = 0; pass < n; ++pass) {
        int pick = -1;
        float best = 0.0f;
        int have_pick = 0;

        for (int v = 0; v < n; ++v) {
            if (indegree_buf[v] == 0) {
                if (!have_pick || node_value[v] > best) {
                    best = node_value[v];
                    pick = v;
                    have_pick = 1;
                }
            }
        }

        if (pick < 0) {
            break;
        }

        order_out[produced++] = pick;
        indegree_buf[pick] = -1;

        const unsigned char *row = adj + pick * adj_stride;
        for (int dst = 0; dst < n; ++dst) {
            if (row[dst] != 0 && indegree_buf[dst] > 0) {
                indegree_buf[dst] -= 1;
            }
        }
    }

    for (int pos = produced - 1; pos >= 0; --pos) {
        int v = order_out[pos];
        float pivot = node_value[v];
        float incoming_tail = 0.0f;

        size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
        vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        ptrdiff_t score_bstride = (ptrdiff_t)scan_stride * (ptrdiff_t)sizeof(float);
        ptrdiff_t adj_bstride = (ptrdiff_t)scan_stride * (ptrdiff_t)adj_stride;

        for (int offset = 0; offset < scan_stride && offset < n; ++offset) {
            int count = ((n - 1 - offset) / scan_stride) + 1;
            if (count <= 0) {
                continue;
            }

            if (count < (int)vlmax) {
                for (int src = offset; src < n; src += scan_stride) {
                    if (adj[src * adj_stride + v] != 0) {
                        float delta = score_out[src] - pivot;
                        if (delta > 0.0f) {
                            incoming_tail += 0.25f * delta;
                        }
                    }
                }
                continue;
            }

            int vec_count = (count / (int)vlmax) * (int)vlmax;
            const float *score_p = score_out + offset;
            const unsigned char *adj_p = adj + (ptrdiff_t)offset * (ptrdiff_t)adj_stride + v;

            for (int t = 0; t < vec_count; t += (int)vlmax) {
                (void)__riscv_vsetvl_e32m4(vlmax);

                vfloat32m4_t vscore = __riscv_vlse32_v_f32m4(score_p, score_bstride, vlmax);
                vuint8m1_t vadj = __riscv_vlse8_v_u8m1(adj_p, adj_bstride, vlmax);

                vbool8_t madj = __riscv_vmsne_vx_u8m1_b8(vadj, 0, vlmax);
                vfloat32m4_t vdelta = __riscv_vfsub_vf_f32m4(vscore, pivot, vlmax);
                vbool8_t mpos = __riscv_vmfgt_vf_f32m4_b8(vdelta, 0.0f, vlmax);
                vbool8_t msel = __riscv_vmand_mm_b8(madj, mpos, vlmax);

                vfloat32m4_t vscaled = __riscv_vfmul_vf_f32m4(vdelta, 0.25f, vlmax);
                vbool8_t mzero = __riscv_vmnot_m_b8(msel, vlmax);
                vscaled = __riscv_vfmerge_vfm_f32m4(vscaled, 0.0f, mzero, vlmax);
                vacc = __riscv_vfadd_vv_f32m4(vacc, vscaled, vlmax);

                score_p += (ptrdiff_t)vlmax * (ptrdiff_t)scan_stride;
                adj_p += (ptrdiff_t)vlmax * adj_bstride;
            }

            for (int src = offset + vec_count * scan_stride; src < n; src += scan_stride) {
                if (adj[src * adj_stride + v] != 0) {
                    float delta = score_out[src] - pivot;
                    if (delta > 0.0f) {
                        incoming_tail += 0.25f * delta;
                    }
                }
            }
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vzero, vlmax);
        float incoming = __riscv_vfmv_f_s_f32m1_f32(vsum) + incoming_tail;

        if (incoming > 0.0f) {
            score_out[v] += incoming;
        }
    }

    return produced;
}
