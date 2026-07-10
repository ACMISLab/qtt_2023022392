/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0064
 * Dataset record id: seed_075_codenet_snippet_794199d7a69a9b18
 * sample_id: seed_075_codenet_snippet_794199d7a69a9b18
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
void seed_fn_075_codenet_snip(
    int n,
    int src,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict deque_buf,
    int deque_cap)
{
    int head = deque_cap / 2;
    int tail = head;
    deque_buf[tail] = src;
    ++tail;
    dist[src] = 0.0f;

    while (head < tail) {
        int v = deque_buf[head];
        ++head;
        if (v < 0 || v >= n) {
            continue;
        }

        float dv = dist[v];
        for (int e = edge_off[v]; e < edge_off[v + 1]; ++e) {
            int to = edge_to[e];
            float w = (float)edge_w[e];
            float nd = dv + w;
            if (dist[to] > nd) {
                dist[to] = nd;
                if (w == 0.0f) {
                    if (head > 0) {
                        --head;
                        deque_buf[head] = to;
                    }
                } else {
                    if (tail < deque_cap) {
                        deque_buf[tail] = to;
                        ++tail;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_075_codenet_snip(
    int n,
    int src,
    const int *restrict edge_off,
    const int *restrict edge_to,
    const _Float16 *restrict edge_w,
    float *restrict dist,
    int *restrict deque_buf,
    int deque_cap)
{
    int head = deque_cap / 2;
    int tail = head;
    deque_buf[tail] = src;
    ++tail;
    dist[src] = 0.0f;

    while (head < tail) {
        int v = deque_buf[head];
        ++head;
        if (v < 0 || v >= n) {
            continue;
        }

        float dv = dist[v];
        int e = edge_off[v];
        int e_end = edge_off[v + 1];
        while (e < e_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(e_end - e));

            vint32m1_t vto = __riscv_vle32_v_i32m1(edge_to + e, vl);
            vfloat16mf2_t w16 = __riscv_vle16_v_f16mf2(edge_w + e, vl);
            vfloat32m1_t w = __riscv_vfwcvt_f_f_v_f32m1(w16, vl);
            vfloat32m1_t nd = __riscv_vfadd_vf_f32m1(w, dv, vl);

            vuint32m1_t uto = __riscv_vreinterpret_v_i32m1_u32m1(vto);
            vuint32m1_t offs = __riscv_vsll_vx_u32m1(uto, 2, vl);
            vfloat32m1_t distv = __riscv_vluxei32_v_f32m1(dist, offs, vl);

            vbool32_t upd = __riscv_vmfgt_vv_f32m1_b32(distv, nd, vl);
            size_t nupd = __riscv_vcpop_m_b32(upd, vl);
            if (nupd) {
                __riscv_vsuxei32_v_f32m1_m(upd, dist, offs, nd, vl);

                vbool32_t w0 = __riscv_vmfeq_vf_f32m1_b32(w, 0.0f, vl);
                vbool32_t zmask = __riscv_vmand_mm_b32(upd, w0, vl);
                vbool32_t nzmask = __riscv_vmand_mm_b32(upd, __riscv_vmnot_m_b32(w0, vl), vl);

                size_t nzero = __riscv_vcpop_m_b32(zmask, vl);
                if (nzero && head > 0) {
                    int push0 = (int)nzero;
                    if (push0 > head) {
                        push0 = head;
                    }
                    vint32m1_t packed0 = __riscv_vcompress_vm_i32m1(vto, zmask, vl);
                    size_t vl0 = __riscv_vsetvl_e32m1((size_t)push0);
                    __riscv_vsse32_v_i32m1(deque_buf + head - 1, -(ptrdiff_t)sizeof(int), packed0, vl0);
                    head -= push0;
                }

                size_t nnz = __riscv_vcpop_m_b32(nzmask, vl);
                int cap_rem = deque_cap - tail;
                if (nnz && cap_rem > 0) {
                    int push1 = (int)nnz;
                    if (push1 > cap_rem) {
                        push1 = cap_rem;
                    }
                    vint32m1_t packed1 = __riscv_vcompress_vm_i32m1(vto, nzmask, vl);
                    size_t vl1 = __riscv_vsetvl_e32m1((size_t)push1);
                    __riscv_vse32_v_i32m1(deque_buf + tail, packed1, vl1);
                    tail += push1;
                }
            }

            e += (int)vl;
        }
    }
}
