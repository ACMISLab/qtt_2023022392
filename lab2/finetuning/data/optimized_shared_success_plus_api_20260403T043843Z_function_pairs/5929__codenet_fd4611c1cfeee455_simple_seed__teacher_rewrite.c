/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5929
 * Dataset record id: teacher::codenet_fd4611c1cfeee455_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd4611c1cfeee455_simple_seed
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
void mark_east_path(char wc, int wl, int *restrict nowx, int nowy, int width, unsigned char *restrict ma) {
    if (wc == 'E') {
        int x0 = *nowx;
        for (int i = 0; i < wl; ++i) {
            int x = x0 + i + 1;
            ma[x * width + nowy] = 0;
        }
        *nowx = x0 + wl;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_east_path(char wc, int wl, int *restrict nowx, int nowy, int width, unsigned char *restrict ma)
{
    if (wc != 'E') {
        return;
    }

    int x0 = *nowx;
    *nowx = x0 + wl;

    if (wl <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)width;
    unsigned char *base = ma + (ptrdiff_t)(x0 + 1) * (ptrdiff_t)width + (ptrdiff_t)nowy;

    int i = 0;
    while (i < wl) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(wl - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vsse8_v_u8m1(base + (ptrdiff_t)i * stride_bytes, stride_bytes, vz, vl);
        i += (int)vl;
    }
}
