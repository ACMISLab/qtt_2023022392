/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6638
 * Dataset record id: teacher::codenet_0e4956ad3dd17c90_variant_a::grounded_direct_v1
 * sample_id: codenet_0e4956ad3dd17c90_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long max_flow(int n, int s, int t, int *residual, int *parent, int *queue, unsigned char *used) {
    long long res = 0;
    while (1) {
        int i = 0;
        while (i < n) {
            used[i] = 0;
            parent[i] = -1;
            i++;
        }

        int head = 0;
        int tail = 0;
        queue[tail++] = s;
        used[s] = 1;

        while (head < tail && !used[t]) {
            int u = queue[head++];
            int v = 0;
            while (v < n) {
                int cap_uv = *(residual + u * n + v);
                if (!used[v] && cap_uv > 0) {
                    used[v] = 1;
                    parent[v] = u;
                    queue[tail++] = v;
                    if (v == t) {
                        break;
                    }
                }
                v++;
            }
        }

        if (!used[t]) {
            break;
        }

        int add = 2147483647;
        int v = t;
        while (v != s) {
            int u = parent[v];
            int cap_uv = residual[u * n + v];
            if (cap_uv < add) {
                add = cap_uv;
            }
            v = u;
        }

        v = t;
        while (v != s) {
            int u = parent[v];
            residual[u * n + v] -= add;
            residual[v * n + u] += add;
            v = u;
        }

        res += (long long)add;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_flow(int n, int s, int t, int *residual, int *parent, int *queue, unsigned char *used)
{
    long long res = 0;

    while (1) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(used + i, vz, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
            vint32m4_t vneg1 = __riscv_vmv_v_x_i32m4(-1, vl);
            __riscv_vse32_v_i32m4(parent + i, vneg1, vl);
            i += (int)vl;
        }

        int head = 0;
        int tail = 0;
        queue[tail++] = s;
        used[s] = 1;

        while (head < tail && !used[t]) {
            int u = queue[head++];
            int *row = residual + (size_t)u * (size_t)n;

            int v = 0;
            while (v < n && !used[t]) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(n - v));

                vint32m4_t vcap = __riscv_vle32_v_i32m4(row + v, vl);
                vuint8m1_t vused = __riscv_vle8_v_u8m1(used + v, vl);

                vbool8_t mask_cap = __riscv_vmsgt_vx_i32m4_b8(vcap, 0, vl);
                vbool8_t mask_unused = __riscv_vmseq_vx_u8m1_b8(vused, 0, vl);
                vbool8_t mask = __riscv_vmand_mm_b8(mask_cap, mask_unused, vl);

                long first = __riscv_vfirst_m_b8(mask, vl);
                if (first >= 0) {
                    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                    while (first >= 0) {
                        int vv = v + (int)first;
                        used[vv] = 1;
                        parent[vv] = u;
                        queue[tail++] = vv;
                        if (vv == t) {
                            break;
                        }

                        vbool8_t m1 = __riscv_vmseq_vx_u32m4_b8(vid, (uint32_t)first, vl);
                        mask = __riscv_vmxor_mm_b8(mask, m1, vl);
                        first = __riscv_vfirst_m_b8(mask, vl);
                    }
                }

                v += (int)vl;
            }
        }

        if (!used[t]) {
            break;
        }

        int add = 2147483647;
        int v = t;
        while (v != s) {
            int u = parent[v];
            int cap_uv = residual[(size_t)u * (size_t)n + (size_t)v];
            if (cap_uv < add) {
                add = cap_uv;
            }
            v = u;
        }

        v = t;
        while (v != s) {
            int u = parent[v];
            residual[(size_t)u * (size_t)n + (size_t)v] -= add;
            residual[(size_t)v * (size_t)n + (size_t)u] += add;
            v = u;
        }

        res += (long long)add;
    }

    return res;
}
