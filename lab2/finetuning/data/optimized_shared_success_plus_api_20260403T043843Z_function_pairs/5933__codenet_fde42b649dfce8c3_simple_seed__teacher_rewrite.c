/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5933
 * Dataset record id: teacher::codenet_fde42b649dfce8c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_fde42b649dfce8c3_simple_seed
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
int con(const char *s){
    int a = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int x = 1;
        char ch = s[i];
        if (ch >= '2' && ch <= '9' && s[i + 1] != '\0') {
            x = ch - '0';
            ++i;
            ch = s[i];
        }
        switch (ch) {
            case 'm': a += 1000 * x; break;
            case 'c': a += 100 * x; break;
            case 'x': a += 10 * x; break;
            case 'i': a += x; break;
            default: break;
        }
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int con(const char *s)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int pending_mult = 0;

    enum { BUF_N = 256 };
    int32_t buf[BUF_N];

    const size_t vl_acc = __riscv_vsetvl_e32m1((size_t)BUF_N);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    size_t pos = 0;
    for (;;) {
        size_t count = 0;

        while (count < (size_t)BUF_N) {
            char ch = s[pos];
            if (ch == '\0')
                break;

            int32_t add = 0;

            if (pending_mult != 0) {
                int x = pending_mult;
                pending_mult = 0;
                switch (ch) {
                    case 'm': add = (int32_t)(1000 * x); break;
                    case 'c': add = (int32_t)(100 * x); break;
                    case 'x': add = (int32_t)(10 * x); break;
                    case 'i': add = (int32_t)x; break;
                    default: add = 0; break;
                }
            } else {
                char next = s[pos + 1];
                if (ch >= '2' && ch <= '9' && next != '\0') {
                    pending_mult = (int)(ch - '0');
                    add = 0;
                } else {
                    switch (ch) {
                        case 'm': add = 1000; break;
                        case 'c': add = 100; break;
                        case 'x': add = 10; break;
                        case 'i': add = 1; break;
                        default: add = 0; break;
                    }
                }
            }

            buf[count++] = add;
            ++pos;
        }

        if (count == 0)
            break;

        size_t off = 0;
        while (off < count) {
            size_t vl = __riscv_vsetvl_e32m1(count - off);
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + off, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            off += vl;
        }

        if (s[pos] == '\0')
            break;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, red, 1);
    return (int)total;
}
