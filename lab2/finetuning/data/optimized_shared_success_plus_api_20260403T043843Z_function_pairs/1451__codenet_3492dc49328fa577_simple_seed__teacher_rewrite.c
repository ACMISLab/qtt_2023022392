/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1451
 * Dataset record id: teacher::codenet_3492dc49328fa577_simple_seed::grounded_direct_v1
 * sample_id: codenet_3492dc49328fa577_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_path_len(const char *ma, int w, const int *cy, const int *cx, int start) {
    int y = cy[start];
    int x = cx[start];
    int ey = cy[start + 1];
    int ex = cx[start + 1];
    int dist = 0;
    while (y != ey || x != ex) {
        int dx = (ex > x) - (ex < x);
        int dy = (ey > y) - (ey < y);
        if (dx != 0) {
            x += dx;
        } else {
            y += dy;
        }
        if (ma[y * w + x] == 'X') {
            return -1;
        }
        dist++;
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_len(const char *ma, int w, const int *cy, const int *cx, int start)
{
    int y0 = cy[start];
    int x0 = cx[start];
    int ey = cy[start + 1];
    int ex = cx[start + 1];

    int dx_step = (ex > x0) - (ex < x0);
    int dy_step = (ey > y0) - (ey < y0);

    int absdx = ex - x0;
    if (absdx < 0) absdx = -absdx;
    int absdy = ey - y0;
    if (absdy < 0) absdy = -absdy;

    if (absdx != 0) {
        const unsigned char *p0 = (const unsigned char *)ma + (ptrdiff_t)y0 * (ptrdiff_t)w;
        const unsigned char *p = p0 + (dx_step > 0 ? (x0 + 1) : ex);
        size_t n = (size_t)absdx;
        while (n > 0) {
            size_t vl = __riscv_vsetvl_e8m1(n);
            vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
            if (__riscv_vfirst_m_b8(m, vl) >= 0) return -1;
            p += vl;
            n -= vl;
        }
    }

    if (absdy != 0) {
        int ystart = (dy_step > 0) ? (y0 + 1) : ey;
        const unsigned char *p = (const unsigned char *)ma + (ptrdiff_t)ystart * (ptrdiff_t)w + ex;
        ptrdiff_t stride = (ptrdiff_t)w;
        size_t n = (size_t)absdy;
        while (n > 0) {
            size_t vl = __riscv_vsetvl_e8m1(n);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
            if (__riscv_vfirst_m_b8(m, vl) >= 0) return -1;
            p += (ptrdiff_t)vl * stride;
            n -= vl;
        }
    }

    return absdx + absdy;
}
