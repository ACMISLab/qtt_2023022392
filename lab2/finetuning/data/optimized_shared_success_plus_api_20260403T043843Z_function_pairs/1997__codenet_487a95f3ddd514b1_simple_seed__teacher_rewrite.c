/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1997
 * Dataset record id: teacher::codenet_487a95f3ddd514b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_487a95f3ddd514b1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void flood_fill8_zero(int h, int w, int *restrict c, int i, int j, int *restrict q) {
    if (h <= 0 || w <= 0) return;
    if (i < 0 || i >= h || j < 0 || j >= w) return;

    int head = 0;
    int tail = 0;
    int start = i * w + j;
    q[tail++] = start;
    c[start] = 0;

    while (head < tail) {
        int cur = q[head++];
        int x = cur / w;
        int y = cur - x * w;

        for (int nx = x - 1; nx <= x + 1; ++nx) {
            for (int ny = y - 1; ny <= y + 1; ++ny) {
                int in_bounds = (nx >= 0 && nx < h && ny >= 0 && ny < w);
                int not_self = (nx != x || ny != y);
                if (in_bounds && not_self) {
                    int nidx = nx * w + ny;
                    if (c[nidx] == 1) {
                        q[tail++] = nidx;
                        c[nidx] = 0;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flood_fill8_zero(int h, int w, int *restrict c, int i, int j, int *restrict q) {
    if (h <= 0 || w <= 0) return;
    if ((unsigned)i >= (unsigned)h || (unsigned)j >= (unsigned)w) return;

    int head = 0;
    int tail = 0;
    int start = i * w + j;
    q[tail++] = start;
    c[start] = 0;

    while (head < tail) {
        int cur = q[head++];
        int x = cur / w;
        int y = cur - x * w;

        for (int nx = x - 1; nx <= x + 1; ++nx) {
            if ((unsigned)nx >= (unsigned)h) continue;

            int row_base = nx * w;

            int ny0 = y - 1;
            int ny2 = y + 1;
            if (ny0 < 0) ny0 = 0;
            if (ny2 >= w) ny2 = w - 1;

            int len = ny2 - ny0 + 1;
            if (len <= 0) continue;

            int base_idx = row_base + ny0;

            if (len == 3) {
                const int offs_init[3] = {0, 1, 2};
                size_t vl = __riscv_vsetvl_e32m1(3);

                vint32m1_t v_offs = __riscv_vle32_v_i32m1((const int32_t *)offs_init, vl);
                vint32m1_t v_vals = __riscv_vle32_v_i32m1((const int32_t *)(c + base_idx), vl);
                vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);

                if (nx == x) {
                    vbool32_t m_self = __riscv_vmseq_vx_i32m1_b32(v_offs, 1, vl);
                    v_vals = __riscv_vmerge_vvm_i32m1(v_vals, v_zero, m_self, vl);
                }

                vbool32_t m_one = __riscv_vmseq_vx_i32m1_b32(v_vals, 1, vl);
                unsigned long cnt = __riscv_vcpop_m_b32(m_one, vl);
                if (cnt != 0) {
                    vint32m1_t v_base = __riscv_vmv_v_x_i32m1(base_idx, vl);
                    vint32m1_t v_idx = __riscv_vadd_vv_i32m1(v_base, v_offs, vl);
                    vint32m1_t v_sel = __riscv_vcompress_vm_i32m1(v_idx, m_one, vl);

                    size_t vlq = __riscv_vsetvl_e32m1((size_t)cnt);
                    __riscv_vse32_v_i32m1((int32_t *)(q + tail), v_sel, vlq);
                    tail += (int)cnt;

                    v_vals = __riscv_vmerge_vvm_i32m1(v_vals, v_zero, m_one, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(c + base_idx), v_vals, vl);
                }
            } else {
                for (int ny = ny0; ny <= ny2; ++ny) {
                    if (nx == x && ny == y) continue;
                    int nidx = row_base + ny;
                    if (c[nidx] == 1) {
                        q[tail++] = nidx;
                        c[nidx] = 0;
                    }
                }
            }
        }
    }
}
