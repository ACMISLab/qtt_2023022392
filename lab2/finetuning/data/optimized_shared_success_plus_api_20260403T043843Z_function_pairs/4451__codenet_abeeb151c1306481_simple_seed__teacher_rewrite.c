/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4451
 * Dataset record id: teacher::codenet_abeeb151c1306481_simple_seed::grounded_direct_v1
 * sample_id: codenet_abeeb151c1306481_simple_seed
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
int simple_seed(int A, int L, int *restrict v) {
    int value = A;
    int t = A;
    int base_len = 1;

    while (t >= 10 || t <= -10) {
        t /= 10;
        ++base_len;
    }
    base_len += (A < 0);

    while (base_len < L) {
        value = (A < 0) ? 0 : value;
        ++base_len;
    }

    v[0] = value;

    for (int i = 1; i <= 20; ++i) {
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int A, int L, int *restrict v)
{
    int value = A;
    int t = A;
    int base_len = 1;

    while (t >= 10 || t <= -10) {
        t /= 10;
        ++base_len;
    }
    base_len += (A < 0);

    if (base_len < L && A < 0) {
        value = 0;
    }

    size_t vl = __riscv_vsetvl_e32m1(8);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vbool32_t m0 = __riscv_vmsltu_vx_u32m1_b32(vid, 1u, vl);
    vint32m1_t vv = __riscv_vmv_v_x_i32m1((int32_t)value, vl);
    __riscv_vse32_v_i32m1_m(m0, (int32_t *)v, vv, vl);

    return 1;
}
