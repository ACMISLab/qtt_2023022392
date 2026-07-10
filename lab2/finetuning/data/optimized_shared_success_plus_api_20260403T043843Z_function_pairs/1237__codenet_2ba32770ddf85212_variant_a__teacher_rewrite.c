/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1237
 * Dataset record id: teacher::codenet_2ba32770ddf85212_variant_a::grounded_direct_v1
 * sample_id: codenet_2ba32770ddf85212_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int push_widest_flow_1d(int n, int source, int sink, int *residual, int max_push, int *parent, int *width) {
    if (n <= 1 || max_push <= 0 || residual == 0 || parent == 0 || width == 0) {
        return 0;
    }
    if (source < 0 || source >= n || sink < 0 || sink >= n || source == sink) {
        return 0;
    }

    int pushed_total = 0;
    while (pushed_total < max_push) {
        for (int i = 0; i < n; ++i) {
            parent[i] = -1;
            width[i] = 0;
        }

        parent[source] = source;
        width[source] = 2147483647;

        for (int pass = 0; pass < n - 1; ++pass) {
            int changed = 0;

            for (int u = 0; u < n; ++u) {
                if (width[u] == 0) {
                    continue;
                }

                int base = u * n;
                for (int v = 0; v < n; ++v) {
                    int cap = residual[base + v];
                    if (cap <= 0) {
                        continue;
                    }

                    int candidate = width[u] < cap ? width[u] : cap;
                    if (candidate > width[v]) {
                        width[v] = candidate;
                        parent[v] = u;
                        changed = 1;
                    }
                }
            }

            if (!changed) {
                break;
            }
        }

        if (parent[sink] < 0 || width[sink] == 0) {
            break;
        }

        int aug = width[sink];
        int remain = max_push - pushed_total;
        if (aug > remain) {
            aug = remain;
        }

        int v = sink;
        while (v != source) {
            int u = parent[v];
            residual[u * n + v] -= aug;
            residual[v * n + u] += aug;
            v = u;
        }

        pushed_total += aug;
    }

    return pushed_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int push_widest_flow_1d(int n, int source, int sink, int *residual, int max_push,
                        int *parent, int *width) {
    if (n <= 1 || max_push <= 0 || residual == 0 || parent == 0 || width == 0) {
        return 0;
    }
    if (source < 0 || source >= n || sink < 0 || sink >= n || source == sink) {
        return 0;
    }

    int pushed_total = 0;
    while (pushed_total < max_push) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            __riscv_vse32_v_i32m1(parent + i, __riscv_vmv_v_x_i32m1(-1, vl), vl);
            __riscv_vse32_v_i32m1(width + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)vl;
        }

        parent[source] = source;
        width[source] = 2147483647;

        for (int pass = 0; pass < n - 1; ++pass) {
            int changed = 0;

            for (int u = 0; u < n; ++u) {
                int wu = width[u];
                if (wu == 0) {
                    continue;
                }

                int base = u * n;
                for (int v = 0; v < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
                    vint32m1_t vcap = __riscv_vle32_v_i32m1(residual + base + v, vl);
                    vbool32_t m_cap_pos = __riscv_vmsgt_vx_i32m1_b32(vcap, 0, vl);

                    vint32m1_t vwid = __riscv_vle32_v_i32m1(width + v, vl);
                    vint32m1_t vwu = __riscv_vmv_v_x_i32m1(wu, vl);
                    vint32m1_t vcand = __riscv_vmin_vv_i32m1(vcap, vwu, vl);

                    vbool32_t m_better = __riscv_vmsgt_vv_i32m1_b32(vcand, vwid, vl);
                    vbool32_t m_upd = __riscv_vmand_mm_b32(m_cap_pos, m_better, vl);

                    if (__riscv_vcpop_m_b32(m_upd, vl)) {
                        changed = 1;
                        __riscv_vse32_v_i32m1_m(m_upd, width + v, vcand, vl);
                        __riscv_vse32_v_i32m1_m(m_upd, parent + v,
                                                __riscv_vmv_v_x_i32m1(u, vl), vl);
                    }

                    v += (int)vl;
                }
            }

            if (!changed) {
                break;
            }
        }

        if (parent[sink] < 0 || width[sink] == 0) {
            break;
        }

        int aug = width[sink];
        int remain = max_push - pushed_total;
        if (aug > remain) {
            aug = remain;
        }

        int v = sink;
        while (v != source) {
            int u = parent[v];
            residual[u * n + v] -= aug;
            residual[v * n + u] += aug;
            v = u;
        }

        pushed_total += aug;
    }

    return pushed_total;
}
