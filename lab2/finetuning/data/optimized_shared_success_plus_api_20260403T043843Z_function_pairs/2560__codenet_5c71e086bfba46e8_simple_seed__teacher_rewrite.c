/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2560
 * Dataset record id: teacher::codenet_5c71e086bfba46e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5c71e086bfba46e8_simple_seed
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
void simple_seed(int *restrict z, int *restrict y) {
    for (int i = 0; i <= 1000; ++i) {
        z[i] = i * i * i;
    }
    for (int j = 0; j <= 1000; ++j) {
        y[j] = j * j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict z, int *restrict y)
{
    const unsigned long n = 1001;

    for (unsigned long i = 0; i < n;) {
        unsigned long vl = __riscv_vsetvl_e32m1(n - i);
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned int)i, vl);
        vint32m1_t vidx_s = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vidx_s, vidx_s, vl);
        vint32m1_t vcu = __riscv_vmul_vv_i32m1(vsq, vidx_s, vl);
        __riscv_vse32_v_i32m1(z + i, vcu, vl);
        i += vl;
    }

    for (unsigned long j = 0; j < n;) {
        unsigned long vl = __riscv_vsetvl_e32m1(n - j);
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned int)j, vl);
        vint32m1_t vidx_s = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vidx_s, vidx_s, vl);
        __riscv_vse32_v_i32m1(y + j, vsq, vl);
        j += vl;
    }
}
