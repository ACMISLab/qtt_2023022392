/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1426
 * Dataset record id: teacher::codenet_332a422412304bda_simple_seed::grounded_direct_v1
 * sample_id: codenet_332a422412304bda_simple_seed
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
int clear_key_runs_len5(int a[5], int key) {
    int res = 0;
    for (int l = 0; l < 5; ) {
        int r;
        for (r = l; r < 5 && a[r] == key; ++r) {
        }
        int len = r - l;
        if (len >= 3) {
            res += key * len;
            for (int j = l; j < r; ++j) {
                a[j] = 0;
            }
        }
        l += (len > 0) ? len : 1;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_key_runs_len5(int a[5], int key)
{
    int res = 0;
    unsigned int bits = 0;
    for (int i = 0; i < 5; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)key, vl);
        unsigned char mbuf[1] = {0};
        __riscv_vsm_v_b32(mbuf, m, vl);
        bits |= ((unsigned int)mbuf[0] & ((1u << vl) - 1u)) << (unsigned int)i;
        i += (int)vl;
    }
    bits &= 0x1Fu;

    for (int l = 0; l < 5; ) {
        if (bits & (1u << (unsigned int)l)) {
            int r = l + 1;
            while (r < 5 && (bits & (1u << (unsigned int)r))) {
                ++r;
            }
            int len = r - l;
            if (len >= 3) {
                res += key * len;
                int j = l;
                while (j < r) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(r - j));
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(a + j), vz, vl);
                    j += (int)vl;
                }
            }
            l += len;
        } else {
            l += 1;
        }
    }
    return res;
}
