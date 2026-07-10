/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7243
 * Dataset record id: teacher::codenet_15d3a5678006c4e7_simple_seed::grounded_direct_v1
 * sample_id: codenet_15d3a5678006c4e7_simple_seed
 * split: test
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
void init_data(const char *maze, int *data, int h, int w, int N)
{
    int i;
    int total = h * w;
    char target = (N == 0) ? 'S' : (char)('0' + N);
    for (i = 0; i < total; ++i) {
        data[i] = (maze[i] == target) ? 0 : 1000000000;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_data(const char *maze, int *data, int h, int w, int N)
{
    int total = h * w;
    char target = (N == 0) ? 'S' : (char)('0' + N);

    if (total <= 0) {
        return;
    }

    size_t i = 0;
    const uint8_t target_u8 = (uint8_t)target;

    while (i < (size_t)total) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)total - i);

        vuint8m1_t vmaze_u8 = __riscv_vle8_v_u8m1((const uint8_t *)maze + i, vl);
        vbool8_t meq = __riscv_vmseq_vx_u8m1_b8(vmaze_u8, target_u8, vl);

        vint32m4_t vfill = __riscv_vmv_v_x_i32m4(1000000000, vl);
        vint32m4_t vout = __riscv_vmerge_vxm_i32m4(vfill, 0, meq, vl);

        __riscv_vse32_v_i32m4((int32_t *)data + i, vout, vl);
        i += vl;
    }
}
