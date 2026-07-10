/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2771
 * Dataset record id: teacher::codenet_663a60824c175a7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_663a60824c175a7a_simple_seed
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
int shortest_path_row(const char *f, int width, int y, int sx, int gx) {
    int x = sx;
    int dist = 0;
    int step = (gx >= sx) ? 1 : -1;
    while (x != gx) {
        x += step;
        if (x < 0 || x >= width) return -1;
        if (f[y * width + x] == 'X') return -1;
        ++dist;
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_path_row(const char *f, int width, int y, int sx, int gx)
{
    if (gx == sx) return 0;

    int step = (gx >= sx) ? 1 : -1;

    if (step > 0) {
        if (sx + 1 < 0) return -1;
        if (gx >= width) return -1;
    } else {
        if (sx - 1 >= width) return -1;
        if (gx < 0) return -1;
    }

    int lo = (step > 0) ? (sx + 1) : gx;
    int hi = (step > 0) ? gx : (sx - 1);
    int len = hi - lo + 1;

    int row_off = y * width;
    const unsigned char *p = (const unsigned char *)(f + row_off + lo);
    size_t remaining = (size_t)len;
    size_t vlmax = __riscv_vsetvlmax_e8m8();
    vbool1_t any_x = __riscv_vmclr_m_b1(vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8(remaining);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);
        vbool1_t m_x = __riscv_vmseq_vx_u8m8_b1(v, (unsigned char)'X', vl);
        any_x = __riscv_vmor_mm_b1(any_x, m_x, vl);
        p += vl;
        remaining -= vl;
    }

    if (__riscv_vcpop_m_b1(any_x, vlmax) != 0) return -1;

    return len;
}
