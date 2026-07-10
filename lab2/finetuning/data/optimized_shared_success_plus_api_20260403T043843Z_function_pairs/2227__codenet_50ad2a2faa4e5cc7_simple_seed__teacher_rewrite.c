/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2227
 * Dataset record id: teacher::codenet_50ad2a2faa4e5cc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_50ad2a2faa4e5cc7_simple_seed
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
int simple_path_step_count(const char *map, int *flag, int h, int w, int start_idx, int target_idx) {
    int x, y, tx, ty, step = 0;
    if (h <= 0 || w <= 0 || start_idx < 0 || target_idx < 0 || start_idx >= h * w || target_idx >= h * w) return -1;
    x = start_idx / w;
    y = start_idx % w;
    tx = target_idx / w;
    ty = target_idx % w;
    flag[start_idx] = 1;
    while (x != tx || y != ty) {
        if (x != tx) x += (tx > x) - (tx < x);
        else y += (ty > y) - (ty < y);
        if (map[x * w + y] == 'X' || flag[x * w + y]) return -1;
        flag[x * w + y] = 1;
        step++;
    }
    return step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_step_count(const char *map, int *flag, int h, int w, int start_idx, int target_idx) {
    int x, y, tx, ty, step = 0;
    if (h <= 0 || w <= 0) return -1;
    if (start_idx < 0 || target_idx < 0) return -1;
    int hw = h * w;
    if (start_idx >= hw || target_idx >= hw) return -1;

    x = start_idx / w;
    y = start_idx % w;
    tx = target_idx / w;
    ty = target_idx % w;

    flag[start_idx] = 1;
    if (x == tx && y == ty) return 0;

    int dx = tx - x;
    int dy = ty - y;
    int sx = (dx > 0) - (dx < 0);
    int sy = (dy > 0) - (dy < 0);
    int adx = dx < 0 ? -dx : dx;
    int ady = dy < 0 ? -dy : dy;

    if (adx) {
        long map_stride = (long)sx * (long)w;
        long flag_stride = map_stride * (long)sizeof(int);

        int pos = 1;
        while (pos <= adx) {
            int remaining = adx - pos + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            int xx = x + pos * sx;
            int idx_base = xx * w + y;
            const int8_t *map_ptr = (const int8_t *)(map + idx_base);
            const int32_t *flag_ptr = (const int32_t *)(flag + idx_base);

            vint8m1_t vmap = __riscv_vlse8_v_i8m1(map_ptr, map_stride, vl);
            vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag_ptr, flag_stride, vl);

            vbool8_t mobs = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)'X', vl);
            vbool32_t mvis = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);

            long first_obs = __riscv_vfirst_m_b8(mobs, vl);
            long first_vis = __riscv_vfirst_m_b32(mvis, vl);
            long first = -1;
            if (first_obs >= 0) first = first_obs;
            if (first_vis >= 0 && (first < 0 || first_vis < first)) first = first_vis;

            if (first < 0) {
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(flag + idx_base), flag_stride, ones, vl);
                step += (int)vl;
                pos += (int)vl;
                continue;
            }

            int ok = (int)first;
            if (ok > 0) {
                size_t vl_ok = __riscv_vsetvl_e32m1((size_t)ok);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl_ok);
                __riscv_vsse32_v_i32m1((int32_t *)(flag + idx_base), flag_stride, ones, vl_ok);
                step += ok;
            }
            return -1;
        }
        x = tx;
    }

    if (ady) {
        long map_stride = (long)sy;
        long flag_stride = map_stride * (long)sizeof(int);

        int base = x * w;
        int pos = 1;
        while (pos <= ady) {
            int remaining = ady - pos + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            int yy = y + pos * sy;
            int idx_base = base + yy;
            const int8_t *map_ptr = (const int8_t *)(map + idx_base);
            const int32_t *flag_ptr = (const int32_t *)(flag + idx_base);

            vint8m1_t vmap = __riscv_vlse8_v_i8m1(map_ptr, map_stride, vl);
            vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag_ptr, flag_stride, vl);

            vbool8_t mobs = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)'X', vl);
            vbool32_t mvis = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);

            long first_obs = __riscv_vfirst_m_b8(mobs, vl);
            long first_vis = __riscv_vfirst_m_b32(mvis, vl);
            long first = -1;
            if (first_obs >= 0) first = first_obs;
            if (first_vis >= 0 && (first < 0 || first_vis < first)) first = first_vis;

            if (first < 0) {
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(flag + idx_base), flag_stride, ones, vl);
                step += (int)vl;
                pos += (int)vl;
                continue;
            }

            int ok = (int)first;
            if (ok > 0) {
                size_t vl_ok = __riscv_vsetvl_e32m1((size_t)ok);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl_ok);
                __riscv_vsse32_v_i32m1((int32_t *)(flag + idx_base), flag_stride, ones, vl_ok);
                step += ok;
            }
            return -1;
        }
        y = ty;
    }

    return step;
}
