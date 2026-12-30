#!/usr/bin/perl
# A sample tool program for June: it lists the plants in a folder and notes
# when one was watered. It speaks MCP over its input and output, one JSON
# message a line, and needs nothing but the perl that every Mac has.
#
#   perl plants.pl FOLDER
#
# FOLDER holds `plants.txt`, one plant a line. `docs/tools-and-skills.md` says
# how to add it.
use strict;
use warnings;
use JSON::PP;

my $file = "$ARGV[0]/plants.txt";
my $json = JSON::PP->new->canonical;
$| = 1;

my $plant = { type => 'string', description => 'The name of the plant, as in the list' };
my @tools = (
    {   name        => 'list_plants',
        description => 'Lists the plants, and when each was watered.',
        inputSchema => { type => 'object', properties => {} },
        annotations => { readOnlyHint => JSON::PP::true },
    },
    {   name        => 'water_plant',
        description => 'Notes that a plant was watered today.',
        inputSchema =>
            { type => 'object', properties => { plant => $plant }, required => ['plant'] },
    },
);

sub list_plants {
    open my $in, '<', $file or die "I cannot read $file\n";
    return join '', <$in>;
}

sub water_plant {
    my $name = shift->{plant};
    my @lines = split /\n/, list_plants();
    my ($at) = grep { $lines[$_] =~ /^\Q$name\E(,|$)/i } 0 .. $#lines;
    die "There is no plant called $name\n" unless defined $at;
    my (undef, undef, undef, $day, $month, $year) = localtime;
    $lines[$at] =~ s/,.*//;
    $lines[$at] .= sprintf ', watered on %d-%02d-%02d', $year + 1900, $month + 1, $day;
    open my $out, '>', $file or die "I cannot write $file\n";
    print $out map { "$_\n" } @lines;
    return "Noted: $lines[$at]";
}

my %run = (list_plants => \&list_plants, water_plant => \&water_plant);

while (my $line = <STDIN>) {
    my $asked = $json->decode($line);
    next unless exists $asked->{id};
    my %reply = (jsonrpc => '2.0', id => $asked->{id});
    if ($asked->{method} eq 'tools/list') {
        $reply{result} = { tools => \@tools };
    }
    elsif ($asked->{method} eq 'tools/call' and my $tool = $run{ $asked->{params}{name} }) {
        my $said = eval { $tool->($asked->{params}{arguments}) };
        my $wrong = $said ? JSON::PP::false : JSON::PP::true;
        $reply{result}
            = { content => [ { type => 'text', text => $said || $@ } ], isError => $wrong };
    }
    else {
        $reply{error} = { code => -32601, message => 'I do not know this request' };
    }
    print $json->encode(\%reply), "\n";
}
