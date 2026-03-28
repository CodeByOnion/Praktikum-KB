import argparse
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def validasiRentang(nama: str, nilai: float, batasBawah: float, batasAtas: float) -> None:
    if not batasBawah <= nilai <= batasAtas:
        raise ValueError(
            f"Nilai {nama} harus berada pada rentang {batasBawah} sampai {batasAtas}."
        )
        
def buatSistemfuzzy():
    suhu = ctrl.Antecedent(np.arange(0,41,1), "suhu")
    kelembapan = ctrl.Antecedent(np.arange(0,101,1), "kelembapan")
    kecepatanKipas = ctrl.Consequent(np.arange(0,101,1), "kecepatanKipas")
    
    suhu["dingin"] = fuzz.trapmf(suhu.universe, [0,0,15,22])
    suhu["normal"] = fuzz.trimf(suhu.universe, [18,25,32])
    suhu["panas"] = fuzz.trapmf(suhu.universe, [28,35,40,40])
    
    kelembapan["kering"] = fuzz.trapmf(kelembapan.universe, [0, 0, 30, 45])
    kelembapan["sedang"] = fuzz.trimf(kelembapan.universe, [35, 50, 65])
    kelembapan["lembap"] = fuzz.trapmf(kelembapan.universe, [55, 70, 100, 100])

    kecepatanKipas["lambat"] = fuzz.trapmf(kecepatanKipas.universe, [0, 0, 25, 40])
    kecepatanKipas["sedang"] = fuzz.trimf(kecepatanKipas.universe, [30, 50, 70])
    kecepatanKipas["cepat"] = fuzz.trapmf(kecepatanKipas.universe, [60, 75, 100, 100])
    
    aturan1 = ctrl.Rule(suhu["dingin"] & kelembapan["kering"], kecepatanKipas["lambat"])
    aturan2 = ctrl.Rule(suhu["dingin"] & kelembapan["sedang"], kecepatanKipas["lambat"])
    aturan3 = ctrl.Rule(suhu["normal"] & kelembapan["kering"], kecepatanKipas["sedang"])
    aturan4 = ctrl.Rule(suhu["normal"] & kelembapan["sedang"], kecepatanKipas["sedang"])
    aturan5 = ctrl.Rule(suhu["normal"] & kelembapan["lembap"], kecepatanKipas["cepat"])
    aturan6 = ctrl.Rule(suhu["panas"] | kelembapan["lembap"], kecepatanKipas["cepat"])
    
    sistemKontrol = ctrl.ControlSystem(
        [aturan1, aturan2, aturan3, aturan4, aturan5, aturan6]
    )
    return suhu, kelembapan, kecepatanKipas, sistemKontrol

SUHU, KELEMBAPAN, KECEPATAN_KIPAS, SISTEM_KONTROL = buatSistemfuzzy()

def tentukanKabelOutput(nilai_output: float) -> str:
    derajatKeanggotaan = {
        label: fuzz.interp_membership(KECEPATAN_KIPAS.universe, term.mf, nilai_output)
        for label, term in KECEPATAN_KIPAS.terms.items()
    }
    return max(derajatKeanggotaan, key=derajatKeanggotaan.get)


def hitungKecepatanKipas(suhuInput: float, kelembapanInput: float) -> tuple[float, str]:
    validasiRentang("suhu", suhuInput, 0, 40)
    validasiRentang("kelembapan", kelembapanInput, 0, 100)

    simulasi = ctrl.ControlSystemSimulation(SISTEM_KONTROL)
    simulasi.input["suhu"] = suhuInput
    simulasi.input["kelembapan"] = kelembapanInput
    simulasi.compute()

    nilai_output = float(simulasi.output["kecepatanKipas"])
    label_output = tentukanKabelOutput(nilai_output)
    return nilai_output, label_output


def tampilkanContoh() -> None:
    contoh_pengujian = [
        (18, 30),
        (27, 55),
        (34, 85),
    ]

    print("Contoh keluaran sistem fuzzy kecepatan kipas:")
    for suhuInput, kelembapanInput in contoh_pengujian:
        hasil, label = hitungKecepatanKipas(suhuInput, kelembapanInput)
        print(
            f"- Suhu {suhuInput} C dan kelembapan {kelembapanInput}% "
            f"-> kecepatan kipas {hasil:.2f} ({label})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sistem logika fuzzy untuk menentukan kecepatan kipas angin."
    )
    parser.add_argument("--suhu", type=float, help="Nilai suhu pada rentang 0-40 C.")
    parser.add_argument(
        "--kelembapan", type=float, help="Nilai kelembapan pada rentang 0-100 persen."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.suhu is None and args.kelembapan is None:
        tampilkanContoh()
        return

    if args.suhu is None or args.kelembapan is None:
        raise SystemExit("Gunakan --suhu dan --kelembapan secara bersamaan.")

    hasil, label = hitungKecepatanKipas(args.suhu, args.kelembapan)
    print(f"Kecepatan kipas: {hasil:.2f}")
    print(f"Kategori output: {label}")


if __name__ == "__main__":
    main()