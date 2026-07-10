/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2300
 * Dataset record id: teacher::codenet_535f555cc4cb4402_simple_seed::grounded_direct_v1
 * sample_id: codenet_535f555cc4cb4402_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void walk(char wc, int wl, int nowx, int *restrict nowy, _Bool *restrict ma, int width) {
    int delta = 0;
    if (wc == 'N') {
        delta = 1;
    } else if (wc == 'S') {
        delta = -1;
    }

    if (delta != 0 && wl > 0) {
        const int start = *nowy;
        for (int i = 0; i < wl; ++i) {
            const int y = start + delta * (i + 1);
            ma[nowx * width + y] = 0;
        }
        *nowy = start + delta * wl;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void walk(char wc, int wl, int nowx, int *restrict nowy, _Bool *restrict ma, int width)
{
    int delta = 0;
    if (wc == 'N')
        delta = 1;
    else if (wc == 'S')
        delta = -1;

    if (delta == 0 || wl <= 0)
        return;

    const int start = *nowy;
    const int base_idx = nowx * width + ((delta > 0) ? (start + 1) : (start - wl));

    unsigned char *p = (unsigned char *)(ma + base_idx);
    size_t n = (size_t)wl;
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(p, vz, vl);
        p += vl;
        n -= vl;
    }

    *nowy = start + delta * wl;
}
