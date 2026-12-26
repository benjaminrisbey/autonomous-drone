# video-sender

Receives the drone's analog video with an RTL8812BU Wi-Fi adapter and sends each picture to the program that
flies the drone. [fpv-snowcatcher](https://github.com/Astro-Pete/fpv-snowcatcher) by Astro-Pete does the
receiving, unchanged and pinned to version 0.4.0. How to use it is in [the main README](../README.md).

The adapter needs Realtek's firmware, `rtw8822b_fw.bin`, in a folder `firmware` beside the program. The download
has it, with its licence. For a program that you build yourself, take it from
[linux-firmware](https://gitlab.com/kernel-firmware/linux-firmware/-/raw/a50c068b4977be0845596e8294b47199ed2c5e2b/rtw88/rtw8822b_fw.bin),
in just this version.

As it is built on fpv-snowcatcher, this folder is under the GNU General Public License, version 2 only
([LICENSE](LICENSE)), unlike the rest of the repository. It is a program of its own, and the two only talk over a
network connection.
