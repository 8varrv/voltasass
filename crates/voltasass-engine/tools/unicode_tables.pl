# Regenerate ../src/unicode.txt using Perl's bundled Unicode database.
# The executable and Cargo build do not use Perl.
use strict;
use warnings;
use Unicode::Normalize qw(getCanon getCombinClass NFC);
open(my $f, '>:raw', $ARGV[0]) or die $!;
my ($lo,$hi);
my $mark_lo;
for my $n (0..0x10ffff) {
    my $c=chr($n);
    if ($c =~ /\p{M}/) {
        $mark_lo //= $n;
    } elsif (defined $mark_lo) {
        print $f "M $mark_lo ", $n-1, "\n"; undef $mark_lo;
    }
    if ($c =~ /\p{L}/) {
        $lo //= $n; $hi=$n;
    } elsif (defined $lo) {
        print $f "L $lo $hi\n"; undef $lo;
    }
    my $cc=getCombinClass($n);
    print $f "C $n $cc\n" if $cc;
    next if $n>=0xac00 && $n<0xd7a4; # algorithmic Hangul
    my $d=getCanon($n);
    next unless defined $d;
    my @parts=unpack('U*',$d);
    print $f "D $n @parts\n";
    if (@parts>=2 && NFC($d) eq $c) {
        my $last=pop @parts;
        my @first=unpack('U*',NFC(pack('U*',@parts)));
        print $f "P $first[0] $last $n\n" if @first==1;
    }
}
