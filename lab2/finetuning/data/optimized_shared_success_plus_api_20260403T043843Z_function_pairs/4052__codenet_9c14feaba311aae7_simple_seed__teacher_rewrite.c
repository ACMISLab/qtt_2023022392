/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4052
 * Dataset record id: teacher::codenet_9c14feaba311aae7_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c14feaba311aae7_simple_seed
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
int minNum(const int *data, int length){
    if (length <= 0) {
        return 0;
    }
    int cnt = data[0];
    for (int i = 1; i < length; ++i) {
        int v = data[i];
        cnt = v < cnt ? v : cnt;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int minNum(const int *data, int length)
{
    if (length <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(data[0], vl);

    for (int i = 0; i < length; i += (int)vl) {
        const unsigned rem = (unsigned)(length - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, data + i, vl);
        vmin = __riscv_vmin_vv_i32m1_m(m, vmin, v, vl);
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
