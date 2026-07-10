/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4912
 * Dataset record id: teacher::codenet_c02b4a877a54168f_simple_seed::grounded_direct_v1
 * sample_id: codenet_c02b4a877a54168f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_grid_path_distance(const char *d, int *data, int w, int h, int start, int target) {
    int x = start % w;
    int y = start / w;
    int tx = target % w;
    int ty = target / w;
    int idx = start;
    data[idx] = 0;
    for (int step = 1; step <= w * h && idx != target; step++) {
        if (x < tx) {
            x++;
        } else if (x > tx) {
            x--;
        } else if (y < ty) {
            y++;
        } else {
            y--;
        }
        idx = y * w + x;
        if (d[idx] == 'X' || data[idx] >= 0) {
            return -1;
        }
        data[idx] = step;
    }
    return (idx == target) ? data[idx] : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_grid_path_distance(const char *d, int *data, int w, int h, int start, int target)
{
    int x = start % w;
    int y = start / w;
    int tx = target % w;
    int ty = target / w;
    int idx = start;
    data[idx] = 0;
    if (idx == target) return data[idx];

    int wh = w * h;
    int step = 1;

    int dx = tx - x;
    if (dx != 0 && step <= wh && idx != target) {
        int dir = (dx > 0) ? 1 : -1;
        int remaining = (dx > 0) ? dx : -dx;

        while (remaining > 0 && step <= wh && idx != target) {
            int allowed = wh - step + 1;
            if (allowed <= 0) break;

            int chunk = remaining < allowed ? remaining : allowed;
            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            const uint8_t *d_base = (const uint8_t *)(d + idx + dir);
            ptrdiff_t d_stride = (ptrdiff_t)dir;
            const int *data_base = data + idx + dir;
            ptrdiff_t data_stride = (ptrdiff_t)dir * (ptrdiff_t)sizeof(int);

            vuint8m1_t vd = __riscv_vlse8_v_u8m1(d_base, d_stride, vl);
            vint32m1_t vseen = __riscv_vlse32_v_i32m1(data_base, data_stride, vl);

            vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vd, (uint8_t)'X', vl);
            vbool32_t ms = __riscv_vmsge_vx_i32m1_b32(vseen, 0, vl);
            unsigned long bad = __riscv_vcpop_m_b8(mx, vl) + __riscv_vcpop_m_b32(ms, vl);
            if (bad != 0) {
                for (size_t j = 0; j < vl; ++j) {
                    x += dir;
                    idx += dir;
                    if (d[idx] == 'X' || data[idx] >= 0) return -1;
                    data[idx] = step;
                    ++step;
                    --remaining;
                    if (idx == target) return data[idx];
                }
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl);
                __riscv_vsse32_v_u32m1((uint32_t *)(data + idx + dir), data_stride, vstep, vl);

                int adv = (int)vl;
                idx += dir * adv;
                x += dir * adv;
                step += adv;
                remaining -= adv;
            }
        }
    }

    int dy = ty - y;
    if (dy != 0 && step <= wh && idx != target) {
        int dir = (dy > 0) ? 1 : -1;
        int remaining = (dy > 0) ? dy : -dy;

        while (remaining > 0 && step <= wh && idx != target) {
            int allowed = wh - step + 1;
            if (allowed <= 0) break;

            int chunk = remaining < allowed ? remaining : allowed;
            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            ptrdiff_t d_stride = (ptrdiff_t)dir * (ptrdiff_t)w;
            ptrdiff_t data_stride = d_stride * (ptrdiff_t)sizeof(int);
            const uint8_t *d_base = (const uint8_t *)(d + idx + dir * w);
            const int *data_base = data + idx + dir * w;

            vuint8m1_t vd = __riscv_vlse8_v_u8m1(d_base, d_stride, vl);
            vint32m1_t vseen = __riscv_vlse32_v_i32m1(data_base, data_stride, vl);

            vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vd, (uint8_t)'X', vl);
            vbool32_t ms = __riscv_vmsge_vx_i32m1_b32(vseen, 0, vl);
            unsigned long bad = __riscv_vcpop_m_b8(mx, vl) + __riscv_vcpop_m_b32(ms, vl);
            if (bad != 0) {
                for (size_t j = 0; j < vl; ++j) {
                    y += dir;
                    idx += dir * w;
                    if (d[idx] == 'X' || data[idx] >= 0) return -1;
                    data[idx] = step;
                    ++step;
                    --remaining;
                    if (idx == target) return data[idx];
                }
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl);
                __riscv_vsse32_v_u32m1((uint32_t *)(data + idx + dir * w), data_stride, vstep, vl);

                int adv = (int)vl;
                idx += dir * adv * w;
                y += dir * adv;
                step += adv;
                remaining -= adv;
            }
        }
    }

    return (idx == target) ? data[idx] : -1;
}
