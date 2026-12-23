# video-sender

Receives the drone's analog video with an RTL8812BU Wi-Fi adapter and sends each picture to the program that
flies the drone. [fpv-snowcatcher](https://github.com/Astro-Pete/fpv-snowcatcher) by Astro-Pete does the
receiving, unchanged and pinned to version 0.4.0. How to use it is in [the main README](../README.md).

As it is built on fpv-snowcatcher, this folder is under the GNU General Public License, version 2 only
([LICENSE](LICENSE)), unlike the rest of the repository. It is a program of its own, and the two only talk over a
network connection.
