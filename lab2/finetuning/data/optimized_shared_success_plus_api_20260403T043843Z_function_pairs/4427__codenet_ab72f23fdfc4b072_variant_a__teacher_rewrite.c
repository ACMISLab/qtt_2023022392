/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4427
 * Dataset record id: teacher::codenet_ab72f23fdfc4b072_variant_a::grounded_direct_v1
 * sample_id: codenet_ab72f23fdfc4b072_variant_a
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
int relax_frontier_strided(const int *weights, int n, const int *frontier, const int *dist_in, int *dist_out, int inf)
{
    int updates = 0;
    for (int i = 0; i < n; ++i) {
        dist_out[i] = dist_in[i];
    }

    for (int u = 0; u < n; ++u) {
        if (frontier[u] == 0) {
            continue;
        }

        int du = dist_in[u];
        if (du >= inf) {
            continue;
        }

        const int *row = weights + u * n;

        for (int v = 0; v < n; v += 2) {
            int w = row[v];
            if (w >= 0 && w < inf && du <= inf - w) {
                int cand = du + w;
                if (cand < dist_out[v]) {
                    dist_out[v] = cand;
                    updates++;
                }
            }
        }

        for (int v = 1; v < n; v += 2) {
            int w = row[v];
            if (w >= 0 && w < inf && du <= inf - w) {
                int cand = du + w;
                if (cand < dist_out[v]) {
                    dist_out[v] = cand;
                    updates++;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_frontier_strided(const int *weights, int n, const int *frontier, const int *dist_in, int *dist_out, int inf)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1(dist_in + i, vl);
        __riscv_vse32_v_i32m1(dist_out + i, vin, vl);
        i += (int)vl;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vupd_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int u = 0; u < n; ++u) {
        if (frontier[u] == 0) {
            continue;
        }

        int du = dist_in[u];
        if (du >= inf) {
            continue;
        }

        const int *row = weights + u * n;

        for (int v = 0; v < n; v += (int)vlmax) {
            int remaining = n - v;
            vbool32_t m_active =
                __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vlmax);

            vint32m1_t vw = __riscv_vle32_v_i32m1_m(m_active, row + v, vlmax);
            vint32m1_t vout = __riscv_vle32_v_i32m1_m(m_active, dist_out + v, vlmax);

            vbool32_t m_w_lt0 = __riscv_vmslt_vx_i32m1_b32(vw, 0, vlmax);
            vbool32_t m_w_ge0 = __riscv_vmnot_m_b32(m_w_lt0, vlmax);
            vbool32_t m_w_lt_inf = __riscv_vmslt_vx_i32m1_b32(vw, inf, vlmax);

            vint32m1_t vinf_minus_w = __riscv_vrsub_vx_i32m1(vw, inf, vlmax);
            vbool32_t m_inf_minus_w_lt_du =
                __riscv_vmslt_vx_i32m1_b32(vinf_minus_w, du, vlmax);
            vbool32_t m_du_le_inf_minus_w =
                __riscv_vmnot_m_b32(m_inf_minus_w_lt_du, vlmax);

            vbool32_t m_valid = __riscv_vmand_mm_b32(m_active, m_w_ge0, vlmax);
            m_valid = __riscv_vmand_mm_b32(m_valid, m_w_lt_inf, vlmax);
            m_valid = __riscv_vmand_mm_b32(m_valid, m_du_le_inf_minus_w, vlmax);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vlmax);
            vbool32_t m_cand_lt_out = __riscv_vmslt_vv_i32m1_b32(vcand, vout, vlmax);
            vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, m_cand_lt_out, vlmax);

            __riscv_vse32_v_i32m1_m(m_update, dist_out + v, vcand, vlmax);
            vupd_acc = __riscv_vadd_vx_u32m1_m(m_update, vupd_acc, 1, vlmax);
        }
    }

    unsigned int upd_buf[vlmax];
    __riscv_vse32_v_u32m1(upd_buf, vupd_acc, vlmax);
    unsigned long long updates = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        updates += (unsigned long long)upd_buf[i];
    }
    return (int)updates;
}
