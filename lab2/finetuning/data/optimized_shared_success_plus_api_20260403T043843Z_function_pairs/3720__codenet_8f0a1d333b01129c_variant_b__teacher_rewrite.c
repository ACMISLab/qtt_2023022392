/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3720
 * Dataset record id: teacher::codenet_8f0a1d333b01129c_variant_b::grounded_direct_v1
 * sample_id: codenet_8f0a1d333b01129c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void build_neighbor_density_map(const int *src, int rows, int cols, int src_stride, unsigned char *dst, int threshold) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = 1;
        }
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = 0;
        dst[(rows - 1) * cols + c] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        dst[r * cols] = 0;
        dst[r * cols + (cols - 1)] = 0;

        for (int c = 1; c < cols - 1; ++c) {
            int center = r * src_stride + c;
            int sum =
                src[center - src_stride - 1] + src[center - src_stride] + src[center - src_stride + 1] +
                src[center - 1] + src[center] + src[center + 1] +
                src[center + src_stride - 1] + src[center + src_stride] + src[center + src_stride + 1];

            dst[r * cols + c] = (unsigned char)(sum >= threshold);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_neighbor_density_map(const int *src, int rows, int cols, int src_stride, unsigned char *dst, int threshold)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols) {
        return;
    }

    const size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e8m8(total - i);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0u, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(dst + i), vz, vl);
        i += vl;
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        unsigned char *const drow = dst + (size_t)r * (size_t)cols;

        const int *const top = src + (size_t)(r - 1) * (size_t)src_stride;
        const int *const mid = src + (size_t)r * (size_t)src_stride;
        const int *const bot = src + (size_t)(r + 1) * (size_t)src_stride;

        int c = 1;
        const int interior_end = cols - 1;
        while (c < interior_end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            const vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
            const vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            const vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);

            const vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            const vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
            const vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

            const vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
            const vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
            const vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(t0, t1, vl);
            s = __riscv_vadd_vv_i32m1(s, t2, vl);
            s = __riscv_vadd_vv_i32m1(s, m0, vl);
            s = __riscv_vadd_vv_i32m1(s, m1, vl);
            s = __riscv_vadd_vv_i32m1(s, m2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);

            const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(s, (int32_t)threshold, vl);
            const vuint8mf4_t vout =
                __riscv_vmerge_vxm_u8mf4(__riscv_vmv_v_x_u8mf4(0u, vl), (uint8_t)1u, m_ge, vl);
            __riscv_vse8_v_u8mf4((uint8_t *)(drow + c), vout, vl);

            c += (int)vl;
        }
    }
}
