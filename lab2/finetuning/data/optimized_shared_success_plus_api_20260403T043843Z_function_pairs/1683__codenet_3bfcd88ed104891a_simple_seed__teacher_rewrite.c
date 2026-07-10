/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1683
 * Dataset record id: teacher::codenet_3bfcd88ed104891a_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bfcd88ed104891a_simple_seed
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
int simple_seed(int n, const int c[5]) {
    int ans = 0;
    int i = 0;
    while (i < 5) {
        while (n - c[i] >= 0) {
            ans++;
            n -= c[i];
        }
        i++;
    }
    ans += n;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, const int c[5])
{
    int ans = 0;

    size_t vl = __riscv_vsetvlmax_e32m1();
    if (vl >= 2) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, 1u, vl);

        for (int i = 0; i < 5; ++i) {
            int ci = c[i];

            if (ci > 0) {
                vuint32m1_t vmul = __riscv_vmul_vx_u32m1(vk, (uint32_t)ci, vl);

                while (n >= ci) {
                    vbool32_t m_gt = __riscv_vmsgtu_vx_u32m1_b32(vmul, (uint32_t)n, vl);
                    long first = __riscv_vfirst_m_b32(m_gt, vl);
                    int cnt = (first < 0) ? (int)vl : (int)first;
                    if (cnt <= 0) {
                        break;
                    }
                    ans += cnt;
                    n -= cnt * ci;
                }
            } else {
                while (n - ci >= 0) {
                    ans++;
                    n -= ci;
                }
            }
        }

        ans += n;
        return ans;
    }

    for (int i = 0; i < 5; ++i) {
        while (n - c[i] >= 0) {
            ans++;
            n -= c[i];
        }
    }

    ans += n;
    return ans;
}
