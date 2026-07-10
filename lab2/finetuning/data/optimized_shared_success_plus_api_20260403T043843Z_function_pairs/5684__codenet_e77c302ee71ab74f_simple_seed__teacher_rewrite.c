/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5684
 * Dataset record id: teacher::codenet_e77c302ee71ab74f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e77c302ee71ab74f_simple_seed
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
int MCXI2i(const char *mcxi) {
    int ans = 0;
    for (int i = 0; mcxi[i] != '\0'; ++i) {
        if (mcxi[i] >= '0' && mcxi[i] <= '9' && mcxi[i + 1] != '\0') {
            int d = mcxi[i] - '0';
            char c = mcxi[i + 1];
            int v = (c == 'M' || c == 'm') ? 1000 :
                    (c == 'C' || c == 'c') ? 100 :
                    (c == 'X' || c == 'x') ? 10 :
                    (c == 'I' || c == 'i') ? 1 : 0;
            ans += d * v;
            ++i;
        } else {
            char c = mcxi[i];
            int v = (c == 'M' || c == 'm') ? 1000 :
                    (c == 'C' || c == 'c') ? 100 :
                    (c == 'X' || c == 'x') ? 10 :
                    (c == 'I' || c == 'i') ? 1 : 0;
            ans += v;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int MCXI2i(const char *mcxi)
{
    int ans = 0;

    int32_t buf[256];
    size_t cnt = 0;

    int i = 0;
    while (mcxi[i] != '\0') {
        int32_t addv;
        char c0 = mcxi[i];

        if (c0 >= '0' && c0 <= '9' && mcxi[i + 1] != '\0') {
            int32_t d = (int32_t)(c0 - '0');
            char c1 = mcxi[i + 1];
            int32_t v = (c1 == 'M' || c1 == 'm') ? 1000 :
                        (c1 == 'C' || c1 == 'c') ? 100 :
                        (c1 == 'X' || c1 == 'x') ? 10 :
                        (c1 == 'I' || c1 == 'i') ? 1 : 0;
            addv = d * v;
            i += 2;
        } else {
            int32_t v = (c0 == 'M' || c0 == 'm') ? 1000 :
                        (c0 == 'C' || c0 == 'c') ? 100 :
                        (c0 == 'X' || c0 == 'x') ? 10 :
                        (c0 == 'I' || c0 == 'i') ? 1 : 0;
            addv = v;
            i += 1;
        }

        buf[cnt++] = addv;

        if (cnt == (size_t)256) {
            size_t off = 0;
            size_t rem = cnt;
            size_t vl_acc = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
            while (rem) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t vdata = __riscv_vle32_v_i32m1(buf + off, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdata, vl);
                off += vl;
                rem -= vl;
            }
            size_t vl_red = __riscv_vsetvl_e32m1(cnt);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl_red);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vl_red);
            ans += (int)__riscv_vmv_x_s_i32m1_i32(vred);
            cnt = 0;
        }
    }

    if (cnt) {
        size_t off = 0;
        size_t rem = cnt;
        size_t vl_acc = __riscv_vsetvl_e32m1(rem);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
        while (rem) {
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vdata = __riscv_vle32_v_i32m1(buf + off, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vdata, vl);
            off += vl;
            rem -= vl;
        }
        size_t vl_red = __riscv_vsetvl_e32m1(cnt);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl_red);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vl_red);
        ans += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    return ans;
}
